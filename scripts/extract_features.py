"""Extraction des descripteurs traditionnels pour chaque image d'un manifeste.

Pour chaque image : chargement validé → prétraitement → membre (M3) → zone
candidate (méthode C) → descripteurs (couleur, LBP, GLCM, Gabor, forme, relatifs).
Les indicateurs de qualité de la segmentation sont enregistrés avec les
descripteurs (statut, part du cadre occupée par la peau, pourcentage de zone, motifs).

Si aucune peau n'est détectée, l'image entière sert de région « skin » (colonne
``skin_fallback = 1``) et les descripteurs de zone valent ``NaN``.

Exemple (depuis ``psoriasis_surface_app``) :

    .venv\\Scripts\\python.exe -I scripts\\extract_features.py --root ..\\scin ^
        --out outputs\\features\\scin_features.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.color_spaces import rgb_to_hsv, rgb_to_lab  # noqa: E402
from src.descriptors import extract_descriptors  # noqa: E402
from src.exceptions import PsoriasisAppError  # noqa: E402
from src.image_loader import load_image_file  # noqa: E402
from src.models import AnalysisParams, DescriptorParams  # noqa: E402
from src.pipeline import run_analysis  # noqa: E402

META_FIELDS = ["case_id", "image_file", "study_class", "shot_type", "efst", "monk_us",
               "label_weight"]
QC_FIELDS = ["status", "issue_codes", "skin_fraction", "skin_fallback", "lesion_percent",
             "body_fallback", "width", "height", "seconds", "error"]


def _init_worker() -> None:
    """Un fil OpenCV par processus : évite la sursouscription des cœurs."""
    import cv2

    cv2.setNumThreads(1)


def process_image(image_path: str) -> dict:
    """Traite une image ; ne lève jamais d'exception (l'erreur est enregistrée)."""
    start = time.perf_counter()
    row: dict = {"error": ""}
    try:
        params = AnalysisParams()
        loaded = load_image_file(image_path, params.limits)
        output = run_analysis(loaded.rgb, params, import_notes=loaded.warnings)
        rgb = output.preprocessed.rgb
        lab, hsv = rgb_to_lab(rgb), rgb_to_hsv(rgb)
        skin = output.body.mask
        fallback = not skin.any()
        if fallback:
            skin = skin.copy()
            skin[...] = True
        lesion_mask = output.lesion.mask if output.lesion is not None else skin & False
        reference = output.lesion.reference if output.lesion is not None else None
        row.update(extract_descriptors(lab, hsv, skin, lesion_mask, reference,
                                       DescriptorParams()))
        area = output.area
        row.update({
            "status": output.result.status.value,
            "issue_codes": ";".join(sorted({i.code for i in output.result.issues})),
            "skin_fraction": round(float(output.body.mask.mean()), 4),
            "skin_fallback": int(fallback),
            "lesion_percent": round(area.percent, 3) if area is not None else math.nan,
            "body_fallback": output.body.fallback or "",
            "width": loaded.width,
            "height": loaded.height,
        })
    except PsoriasisAppError as exc:
        row.update({"status": "ERREUR", "error": exc.message_fr})
    except Exception as exc:  # noqa: BLE001 - une image ne doit pas arrêter le lot
        row.update({"status": "ERREUR", "error": f"{type(exc).__name__}: {exc}"})
    row["seconds"] = round(time.perf_counter() - start, 2)
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extraction des descripteurs")
    parser.add_argument("--root", type=Path, required=True,
                        help="Dossier contenant selection.csv et images/")
    parser.add_argument("--out", type=Path, required=True, help="Fichier CSV de sortie")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=0, help="N premières images (essai)")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    with (args.root / "selection.csv").open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    unique: dict[str, dict] = {}
    for row in manifest:
        unique.setdefault(row["image_file"], row)   # une image listée deux fois : une ligne
    items = list(unique.values())[: args.limit or None]
    images_dir = args.root / "images"

    results: dict[str, dict] = {}
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as pool:
        futures = {pool.submit(process_image, str(images_dir / item["image_file"])):
                   item["image_file"] for item in items}
        for done, future in enumerate(as_completed(futures), start=1):
            results[futures[future]] = future.result()
            if done % 50 == 0 or done == len(futures):
                elapsed = time.perf_counter() - started
                print(f"  {done}/{len(futures)} images ({elapsed:.0f} s)", flush=True)

    feature_names: list[str] = []
    for res in results.values():
        for key in res:
            if key not in QC_FIELDS and key not in feature_names:
                feature_names.append(key)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=META_FIELDS + QC_FIELDS + feature_names,
                                extrasaction="ignore", restval="")
        writer.writeheader()
        for item in items:
            res = results[item["image_file"]]
            writer.writerow({**{k: item.get(k, "") for k in META_FIELDS}, **res})
    n_errors = sum(1 for r in results.values() if r.get("status") == "ERREUR")
    print(f"Écrit : {args.out} ({len(items)} images, {n_errors} erreurs, "
          f"{len(feature_names)} descripteurs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

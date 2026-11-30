"""Sélection et téléchargement reproductibles d'un sous-ensemble du jeu SCIN.

SCIN (*Skin Condition Image Network*, Google Research, 2024) est distribué sous
la « SCIN Data Use License » : reproduction, partage et œuvres adaptées autorisés,
avec attribution, mention de la licence et des modifications ; **toute tentative
de ré-identification est interdite**. Le texte de la licence est conservé à côté
des données (``metadata/LICENSE.txt``).

Ce script est un outil d'acquisition de données, **séparé de l'application** (qui
n'effectue aucun accès réseau). Il :

1. lit ``scin_cases.csv`` et ``scin_labels.csv`` (téléchargés au préalable) ;
2. attribue à chaque cas l'étiquette **principale** des dermatologues (condition de
   poids maximal dans ``weighted_skin_condition_label``), en excluant les cas sans
   étiquette et les ex æquo ;
3. retient les cas dont l'étiquette principale appartient aux classes d'étude ;
4. écrit le manifeste ``selection.csv`` (une ligne par image) ;
5. télécharge les images correspondantes depuis le compartiment public
   ``dx-scin-public-data`` (reprise possible : les fichiers présents sont ignorés).

Exemples (depuis ``psoriasis_surface_app``) :

    .venv\\Scripts\\python.exe -I scripts\\download_scin.py --root ..\\scin --dry-run
    .venv\\Scripts\\python.exe -I scripts\\download_scin.py --root ..\\scin
"""

from __future__ import annotations

import argparse
import ast
import collections
import csv
import sys
import time
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

BUCKET_URL = "https://storage.googleapis.com/dx-scin-public-data/"
USER_AGENT = "espace-research-downloader/0.1"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Classes d'étude → noms d'étiquettes SCIN (après la normalisation faite par SCIN).
DEFAULT_CLASSES: dict[str, tuple[str, ...]] = {
    "psoriasis": ("Psoriasis", "Inverse psoriasis"),
    "eczema": ("Eczema",),
    "lichen_planus": ("Lichen planus/lichenoid eruption",),
    "pityriasis_rosea": ("Pityriasis rosea",),
    "rosacea": ("Rosacea",),
}

MANIFEST_FIELDS = [
    "case_id", "image_path", "image_file", "shot_type", "study_class", "scin_label",
    "label_weight", "efst", "monk_us", "monk_india",
]


@dataclass(frozen=True)
class SelectedImage:
    case_id: str
    image_path: str          # chemin dans le compartiment (dataset/images/…png)
    shot_type: str
    study_class: str
    scin_label: str
    label_weight: float
    efst: str                # Fitzpatrick estimé par les dermatologues (mode), ou ""
    monk_us: str
    monk_india: str

    @property
    def image_file(self) -> str:
        return Path(self.image_path).name


def read_csv(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["case_id"]: row for row in csv.DictReader(handle)}


def primary_label(raw: str) -> tuple[str, float] | None:
    """Étiquette de poids maximal ; ``None`` si absente, vide ou ex æquo."""
    if not raw or not raw.strip():
        return None
    weights = ast.literal_eval(raw)   # littéral Python (dict) : évaluation sûre
    if not isinstance(weights, dict) or not weights:
        return None
    ranked = sorted(weights.items(), key=lambda item: float(item[1]), reverse=True)
    if len(ranked) > 1 and float(ranked[0][1]) == float(ranked[1][1]):
        return None
    return str(ranked[0][0]), float(ranked[0][1])


def _mode(values: Iterable[str]) -> str:
    kept = [v for v in values if v and v.upper() not in {"NONE_SELECTED", "NONE", "NAN"}]
    if not kept:
        return ""
    counts = collections.Counter(kept).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return ""
    return counts[0][0]


def select_images(
    cases: dict[str, dict[str, str]],
    labels: dict[str, dict[str, str]],
    classes: dict[str, tuple[str, ...]] | None = None,
    min_weight: float = 0.0,
) -> list[SelectedImage]:
    """Retient les images des cas dont l'étiquette principale appartient aux classes d'étude."""
    classes = classes or DEFAULT_CLASSES
    reverse = {name: key for key, names in classes.items() for name in names}
    selected: list[SelectedImage] = []
    for case_id in sorted(labels):
        label = primary_label(labels[case_id].get("weighted_skin_condition_label", ""))
        if label is None or label[0] not in reverse or label[1] < min_weight:
            continue
        case = cases.get(case_id)
        if case is None:
            continue
        row = labels[case_id]
        efst = _mode(
            row.get(f"dermatologist_fitzpatrick_skin_type_label_{i}", "") for i in (1, 2, 3)
        )
        for index in (1, 2, 3):
            path = (case.get(f"image_{index}_path") or "").strip()
            if not path:
                continue
            selected.append(SelectedImage(
                case_id=case_id,
                image_path=path,
                shot_type=case.get(f"image_{index}_shot_type", ""),
                study_class=reverse[label[0]],
                scin_label=label[0],
                label_weight=round(label[1], 4),
                efst=efst,
                monk_us=row.get("monk_skin_tone_label_us", ""),
                monk_india=row.get("monk_skin_tone_label_india", ""),
            ))
    return selected


def write_manifest(images: list[SelectedImage], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for img in images:
            writer.writerow({
                "case_id": img.case_id, "image_path": img.image_path,
                "image_file": img.image_file, "shot_type": img.shot_type,
                "study_class": img.study_class, "scin_label": img.scin_label,
                "label_weight": img.label_weight, "efst": img.efst,
                "monk_us": img.monk_us, "monk_india": img.monk_india,
            })


def download_one(image_path: str, destination: Path, retries: int = 3) -> str:
    """Télécharge une image (écriture atomique). Renvoie « ok », « présent » ou l'erreur."""
    if destination.exists() and destination.stat().st_size > 0:
        return "présent"
    if not image_path.startswith("dataset/images/") or ".." in image_path:
        return "chemin refusé"
    url = BUCKET_URL + image_path
    temporary = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = response.read()
            if not data.startswith(PNG_SIGNATURE):
                return "contenu non PNG"
            temporary.write_bytes(data)
            temporary.replace(destination)
            return "ok"
        except OSError as exc:
            if attempt == retries:
                return f"échec : {type(exc).__name__}"
            time.sleep(2.0 * attempt)
    return "échec"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, required=True,
                        help="Dossier SCIN (contient metadata/ ; images/ sera créé)")
    parser.add_argument("--min-weight", type=float, default=0.0,
                        help="Poids minimal de l'étiquette principale (défaut : 0)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true",
                        help="Écrit le manifeste et affiche les effectifs sans télécharger")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    metadata = args.root / "metadata"
    cases = read_csv(metadata / "scin_cases.csv")
    labels = read_csv(metadata / "scin_labels.csv")
    images = select_images(cases, labels, min_weight=args.min_weight)
    write_manifest(images, args.root / "selection.csv")

    per_class = collections.defaultdict(lambda: [set(), 0])
    for img in images:
        per_class[img.study_class][0].add(img.case_id)
        per_class[img.study_class][1] += 1
    print(f"Manifeste : {args.root / 'selection.csv'}")
    for key in DEFAULT_CLASSES:
        n_cases, n_images = len(per_class[key][0]), per_class[key][1]
        print(f"  {key:18s} cas = {n_cases:4d}   images = {n_images:5d}")
    n_cases = len({i.case_id for i in images})
    print(f"  {'TOTAL':18s} cas = {n_cases:4d}   images = {len(images):5d}")
    if args.dry_run:
        return 0

    out_dir = args.root / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    status = collections.Counter()
    unique = {img.image_path: img for img in images}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(download_one, path, out_dir / Path(path).name): path
                   for path in unique}
        for done, future in enumerate(as_completed(futures), start=1):
            status[future.result()] += 1
            if done % 100 == 0 or done == len(futures):
                print(f"  {done}/{len(futures)} {dict(status)}", flush=True)
    failures = {k: v for k, v in status.items() if k not in {"ok", "présent"}}
    print("Terminé." if not failures else f"Terminé avec des échecs : {failures}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())

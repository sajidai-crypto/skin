"""Audit du jeu de données Kaggle (dossier ``dataset``).

Inventorie chaque fichier image : partition (train/val), classe déclarée
(NORMAL/PSORIASIS), sous-catégorie déduite du nom de fichier, format, poids,
dimensions, décodabilité, empreintes (MD5 exact et dHash perceptuel) et
indicateur d'augmentation Roboflow.

Fichiers produits (dans ``outputs/dataset_audit/`` par défaut) :

- ``inventory.csv``      : une ligne par fichier ;
- ``summary.json``       : statistiques agrégées ;
- ``subset_plaque.csv``  : sous-ensemble « psoriasis en plaques » dédoublonné,
  candidat pour les essais qualitatifs de segmentation ;
- ``subset_plaque_contact_sheet.jpg`` : planche contact numérotée de ce
  sous-ensemble (revue visuelle interne, ne pas diffuser).

Le script ne modifie, ne déplace et ne copie aucune image.

Usage (depuis la racine de l'application) ::

    .venv\\Scripts\\python -I scripts\\audit_dataset.py [--dataset CHEMIN] [--out CHEMIN]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import sys
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# Le mode isolé (-I) n'ajoute pas le dossier du script à sys.path : on ajoute
# explicitement la racine de l'application pour importer ``config``.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".avif", ".bmp", ".tif", ".tiff"}
ROBOFLOW_SUFFIX = re.compile(r"_(jpe?g|png|webp)\.rf\.[0-9a-f]+$", re.IGNORECASE)
TRAILING_INDEX = re.compile(r"[-_ ]*\(?\d+(\.\d+)?\)?$")

# Catégories exclues d'office de l'étude, quelle que soit la classe déclarée :
# zones intimes (sensibilité éthique) et images non photographiques.
# Frontière explicite obligatoire : une simple recherche de sous-chaîne
# classerait « lichen-pl-ANUS » parmi les zones intimes. Le mot-clé doit être
# précédé d'un début de nom, d'un caractère non alphabétique, ou d'un préfixe
# collé connu des noms DermNet (« 08psoriasisanus », « 08lsaanal »).
EXCLUDED_CATEGORIES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:^|[^a-z]|psoriasis|lsa)"
                r"(?:penis|vulva|vagin|anus|anal|genital|groin|gluteal)"),
     "exclu - zone intime"),
    (re.compile(r"histolog"), "exclu - histologie (pas une photographie cutanee)"),
]

PSORIASIS_FORMS: list[tuple[tuple[str, ...], str]] = [
    (("plaque",), "psoriasis - plaques chroniques"),
    (("guttate",), "psoriasis - en gouttes"),
    (("palm", "sole"), "psoriasis - palmo-plantaire"),
    (("scalp",), "psoriasis - cuir chevelu"),
    (("nail", "onycholysis", "pitting", "oilspot", "oil-spot"), "psoriasis - ungueal"),
    (("pustular",), "psoriasis - pustuleux"),
    (("erythroderm",), "psoriasis - erythrodermique"),
    (("invers", "flexural", "intertrig"), "psoriasis - inverse"),
    (("hand", "digit"), "psoriasis - main et doigts"),
]


@dataclass
class ImageRecord:
    """Description d'un fichier du jeu de données."""

    split: str
    declared_class: str
    filename: str
    relative_path: str
    base_key: str
    subcategory: str
    roboflow_augmented: bool
    extension: str
    size_bytes: int
    decodable: bool
    error: str
    format: str
    mode: str
    width: int
    height: int
    md5: str
    dhash: str
    reference_match: str = ""   # sous-catégorie d'un quasi-doublon dans un inventaire de référence


UNLABELED = "non etiquete (nom de fichier non informatif)"


def classify_name(declared_class: str, stem: str) -> tuple[str, str, bool]:
    """Déduit (clé de base, sous-catégorie, augmentation Roboflow) du nom de fichier."""
    roboflow = bool(ROBOFLOW_SUFFIX.search(stem))
    base = ROBOFLOW_SUFFIX.sub("", stem)
    base_key = base.lower()
    if declared_class.upper() == "NORMAL":
        return base_key, "normal", roboflow
    label = TRAILING_INDEX.sub("", base).lower()
    for pattern, name in EXCLUDED_CATEGORIES:
        if pattern.search(label):
            return base_key, name, roboflow
    if "psoria" in label:
        for keywords, name in PSORIASIS_FORMS:
            if any(k in label for k in keywords):
                return base_key, name, roboflow
        return base_key, "psoriasis - forme non precisee", roboflow
    return base_key, f"autre dermatose : {label}", roboflow


def difference_hash(image: Image.Image, size: int = 8) -> str:
    """Empreinte perceptuelle dHash (64 bits) en hexadécimal."""
    gray = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    return np.packbits(bits).tobytes().hex()


def inspect_file(
    path: Path, root: Path, split: str, declared_class: str, unlabeled: bool = False,
) -> ImageRecord:
    """Lit un fichier image (lecture seule) et construit son enregistrement."""
    data = path.read_bytes()
    base_key, subcategory, roboflow = classify_name(declared_class, path.stem)
    if unlabeled:
        subcategory = UNLABELED
    record = ImageRecord(
        split=split, declared_class=declared_class, filename=path.name,
        relative_path=path.relative_to(root).as_posix(),
        base_key=base_key, subcategory=subcategory, roboflow_augmented=roboflow,
        extension=path.suffix.lower().lstrip("."), size_bytes=len(data),
        decodable=False, error="", format="", mode="", width=0, height=0,
        md5=hashlib.md5(data).hexdigest(), dhash="",
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                img.load()
                record.format = img.format or ""
                record.mode = img.mode
                record.width, record.height = img.size
                record.dhash = difference_hash(img)
        record.decodable = True
    except Exception as exc:  # audit : toute erreur de décodage est consignée
        record.error = f"{type(exc).__name__}: {exc}"[:200]
    return record


def _image_files(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def collect(dataset_dir: Path, flat_class: str | None = None) -> list[ImageRecord]:
    """Inspecte chaque image.

    - Mode structuré (défaut) : ``dataset/<split>/<classe>/*.jpg``.
    - Mode plat (``flat_class``) : toutes les images sont directement dans
      ``dataset_dir`` et reçoivent la classe indiquée ; les noms de fichiers
      sont réputés non informatifs (sous-catégorie « non étiquetée »).
    """
    if flat_class:
        files = _image_files(dataset_dir)
        print(f"  {dataset_dir.name} (plat, classe {flat_class}) : {len(files)} fichiers")
        return [
            inspect_file(p, dataset_dir, dataset_dir.name, flat_class, unlabeled=True)
            for p in files
        ]
    records: list[ImageRecord] = []
    for split_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            files = _image_files(class_dir)
            print(f"  {split_dir.name}/{class_dir.name} : {len(files)} fichiers")
            records.extend(
                inspect_file(p, dataset_dir, split_dir.name, class_dir.name) for p in files)
    return records


def match_reference(
    records: list[ImageRecord], reference_csv: Path, max_hamming: int = 5,
) -> None:
    """Renseigne ``reference_match`` par recherche de quasi-doublons (dHash).

    Deux images sont considérées comme quasi-identiques si la distance de
    Hamming entre leurs dHash 64 bits est ≤ ``max_hamming`` (robuste au
    redimensionnement et à la recompression, pas aux recadrages importants).
    La sous-catégorie retenue est la plus fréquente parmi les correspondances.
    """
    with reference_csv.open(encoding="utf-8-sig") as fh:
        reference = [r for r in csv.DictReader(fh) if r["dhash"]]
    ref_hashes = np.array([int(r["dhash"], 16) for r in reference], dtype=np.uint64)
    ref_md5 = defaultdict(list)
    for r in reference:
        ref_md5[r["md5"]].append(r["subcategory"])
    for record in records:
        if not record.dhash:
            continue
        exact = ref_md5.get(record.md5)
        if exact:
            record.reference_match = Counter(exact).most_common(1)[0][0]
            continue
        distances = np.bitwise_count(ref_hashes ^ np.uint64(int(record.dhash, 16)))
        close = np.flatnonzero(distances <= max_hamming)
        if close.size:
            subcats = Counter(reference[i]["subcategory"] for i in close)
            record.reference_match = subcats.most_common(1)[0][0]


def duplicate_groups(records: list[ImageRecord], attr: str) -> list[list[ImageRecord]]:
    """Groupes de fichiers partageant la même valeur d'attribut (non vide)."""
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in records:
        value = getattr(r, attr)
        if value:
            groups[value].append(r)
    return [g for g in groups.values() if len(g) > 1]


def summarize(records: list[ImageRecord]) -> dict:
    """Calcule les statistiques agrégées de l'audit."""
    ok = [r for r in records if r.decodable]
    widths = [r.width for r in ok]
    heights = [r.height for r in ok]

    md5_groups = duplicate_groups(records, "md5")
    dhash_groups = duplicate_groups(ok, "dhash")
    base_groups = duplicate_groups(records, "base_key")

    def splits_of(group: list[ImageRecord]) -> set[str]:
        return {r.split for r in group}

    cross_split_base = [g for g in base_groups if len(splits_of(g)) > 1]
    cross_split_dhash = [g for g in dhash_groups if len(splits_of(g)) > 1]
    cross_class_dhash = [g for g in dhash_groups if len({r.declared_class for r in g}) > 1]

    by_class_sub = Counter((r.declared_class, r.subcategory) for r in records)
    return {
        "total_files": len(records),
        "decodable": len(ok),
        "decode_failures": [
            {"file": f"{r.split}/{r.declared_class}/{r.filename}", "error": r.error}
            for r in records if not r.decodable
        ],
        "by_split_and_class": {
            f"{s}/{c}": n for (s, c), n in sorted(
                Counter((r.split, r.declared_class) for r in records).items())
        },
        "by_declared_class_and_subcategory": {
            f"{c} | {sub}": n for (c, sub), n in sorted(
                by_class_sub.items(), key=lambda kv: (kv[0][0], -kv[1]))
        },
        "formats": dict(Counter(r.format or f"(non décodé .{r.extension})" for r in records)),
        "modes": dict(Counter(r.mode for r in ok)),
        "roboflow_augmented_files": sum(r.roboflow_augmented for r in records),
        "unique_base_names": len({(r.declared_class, r.base_key) for r in records}),
        "exact_duplicate_groups_md5": len(md5_groups),
        "files_in_exact_duplicate_groups": sum(len(g) for g in md5_groups),
        "perceptual_duplicate_groups_dhash": len(dhash_groups),
        "files_in_perceptual_duplicate_groups": sum(len(g) for g in dhash_groups),
        "base_names_present_in_train_and_val": len(cross_split_base),
        "perceptual_duplicates_across_train_val": len(cross_split_dhash),
        "perceptual_duplicates_across_classes": len(cross_class_dhash),
        "width_px": _describe(widths),
        "height_px": _describe(heights),
        "images_below_min_side": sum(
            min(r.width, r.height) < config.MIN_IMAGE_SIDE_PX for r in ok),
    }


def _describe(values: list[int]) -> dict:
    if not values:
        return {}
    return {"min": min(values), "median": statistics.median(values), "max": max(values)}


def plaque_subset(records: list[ImageRecord]) -> list[ImageRecord]:
    """Sous-ensemble plaques chroniques : décodable, côté >= minimum, une image par base.

    Pour chaque nom de base, on préfère l'original non augmenté ; les
    doublons perceptuels exacts (même dHash) sont ensuite éliminés.
    """
    candidates = [
        r for r in records
        if r.decodable and r.subcategory == "psoriasis - plaques chroniques"
        and min(r.width, r.height) >= config.MIN_IMAGE_SIDE_PX
    ]
    by_base: dict[str, list[ImageRecord]] = defaultdict(list)
    for r in candidates:
        by_base[r.base_key].append(r)
    chosen: list[ImageRecord] = []
    seen_hashes: set[str] = set()
    for base in sorted(by_base):
        group = sorted(by_base[base], key=lambda r: (r.roboflow_augmented, r.split, r.filename))
        best = group[0]
        if best.dhash in seen_hashes:
            continue
        seen_hashes.add(best.dhash)
        chosen.append(best)
    return chosen


def write_contact_sheet(
    records: list[ImageRecord], dataset_dir: Path, path: Path,
    thumb_px: int = 120, columns: int = 12, first_index: int = 0,
) -> None:
    """Planche contact numérotée pour revue visuelle.

    Les numéros affichés sont les rangs des images dans le CSV correspondant
    (à partir de ``first_index``). Usage strictement interne : les images
    restent soumises à leur licence d'origine ; la planche ne doit pas être
    diffusée.
    """
    from PIL import ImageDraw

    rows = (len(records) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * thumb_px, max(rows, 1) * thumb_px), "white")
    draw = ImageDraw.Draw(sheet)
    for offset, record in enumerate(records):
        with Image.open(dataset_dir / record.relative_path) as img:
            thumb = img.convert("RGB")
            thumb.thumbnail((thumb_px - 4, thumb_px - 4))
        x, y = (offset % columns) * thumb_px, (offset // columns) * thumb_px
        sheet.paste(thumb, (x + 2, y + 2))
        draw.rectangle((x + 2, y + 2, x + 34, y + 16), fill="black")
        draw.text((x + 4, y + 3), str(first_index + offset), fill="white")
    sheet.save(path, quality=85)


def write_contact_sheets(
    records: list[ImageRecord], dataset_dir: Path, out_dir: Path, stem: str,
    per_sheet: int = 192, columns: int = 16, thumb_px: int = 100,
) -> int:
    """Découpe une longue liste en plusieurs planches ; renvoie le nombre de planches."""
    count = 0
    for start in range(0, len(records), per_sheet):
        count += 1
        write_contact_sheet(
            records[start:start + per_sheet], dataset_dir,
            out_dir / f"{stem}_{count:02d}.jpg", thumb_px, columns, first_index=start,
        )
    return count


def write_csv(path: Path, records: list[ImageRecord]) -> None:
    fields = list(ImageRecord.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(r) for r in records)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", type=Path, default=config.DATASET_DIR)
    parser.add_argument("--out", type=Path, default=config.OUTPUTS_DIR / "dataset_audit")
    parser.add_argument(
        "--flat-class", default=None,
        help="Dossier plat d'images d'une seule classe (ex. PSORIASIS) au lieu de split/classe",
    )
    parser.add_argument(
        "--compare-with", type=Path, default=None,
        help="inventory.csv de référence pour rechercher des quasi-doublons (dHash)",
    )
    args = parser.parse_args(argv)
    # Console Windows : forcer l'UTF-8 pour les accents des messages.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    if not args.dataset.is_dir():
        print(f"[ERREUR] Dossier introuvable : {args.dataset}")
        return 1
    Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"Audit de : {args.dataset}")
    records = collect(args.dataset, args.flat_class)
    if args.compare_with:
        match_reference(records, args.compare_with)
    summary = summarize(records)
    if args.compare_with:
        matches = Counter(r.reference_match for r in records if r.reference_match)
        summary["reference_inventory"] = str(args.compare_with)
        summary["files_with_reference_match"] = sum(matches.values())
        summary["reference_match_by_subcategory"] = dict(matches.most_common())

    write_csv(args.out / "inventory.csv", records)
    if args.flat_class:
        decodable = [r for r in records if r.decodable]
        summary["contact_sheets"] = write_contact_sheets(
            decodable, args.dataset, args.out, "contact_sheet")
    else:
        subset = plaque_subset(records)
        summary["plaque_subset_size"] = len(subset)
        write_csv(args.out / "subset_plaque.csv", subset)
        write_contact_sheet(subset, args.dataset, args.out / "subset_plaque_contact_sheet.jpg")
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nRésultats écrits dans : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

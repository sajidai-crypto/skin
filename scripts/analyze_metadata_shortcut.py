"""Contrôle des « raccourcis » : les classes sont-elles séparables SANS regarder les pixels ?

Un classifieur n'utilise ici que des métadonnées de fichier (dimensions, rapport
d'aspect, format, mode, octets par pixel). S'il atteint une performance élevée,
les deux classes diffèrent par leur *source* (appareil, site, export) et un
classifieur d'images risque d'apprendre cette source plutôt que l'aspect de la
peau. Ce contrôle conditionne le protocole de classification (normalisation des
images, masquage du filigrane, restriction à la peau).

Entrée  : outputs/dataset_audit/inventory.csv (produit par audit_dataset.py)
Sortie  : outputs/dataset_audit/metadata_shortcut.json

Usage ::

    .venv\\Scripts\\python -I scripts\\analyze_metadata_shortcut.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

AUDIT_DIR = config.OUTPUTS_DIR / "dataset_audit"
EXCLUDED_PREFIX = "exclu"
FORMATS = ("JPEG", "PNG", "WEBP", "AVIF")


def load_inventory(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig") as fh:
        return [row for row in csv.DictReader(fh) if row["decodable"] == "True"]


def duplicate_groups(rows: list[dict[str, str]]) -> np.ndarray:
    """Identifiant de groupe : fichiers liés par nom de base, MD5 ou dHash (union-find).

    Les doublons restent ainsi dans le même pli de validation croisée.
    """
    parent = list(range(len(rows)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key in ("base_key", "md5", "dhash"):
        first_seen: dict[str, int] = {}
        for i, row in enumerate(rows):
            value = row[key] if key != "base_key" else f"{row['declared_class']}|{row[key]}"
            if value in first_seen:
                parent[find(i)] = find(first_seen[value])
            else:
                first_seen[value] = i
    return np.array([find(i) for i in range(len(rows))])


def metadata_features(rows: list[dict[str, str]], dims_only: bool) -> np.ndarray:
    features = []
    for row in rows:
        w, h = int(row["width"]), int(row["height"])
        vector = [w, h]
        if not dims_only:
            vector += [
                w / h,
                w * h / 1e6,
                int(row["size_bytes"]) / (w * h),
                *[float(row["format"] == f) for f in FORMATS],
                float(row["mode"] != "RGB"),
            ]
        features.append(vector)
    return np.asarray(features, dtype=np.float64)


def grouped_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """Validation croisée 5 plis stratifiée par groupes de doublons."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
    bal_acc, auc = [], []
    for train, test in cv.split(X, y, groups):
        model = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=config.RANDOM_SEED,
            n_jobs=-1,
        )
        model.fit(X[train], y[train])
        bal_acc.append(balanced_accuracy_score(y[test], model.predict(X[test])))
        auc.append(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))
    return {
        "balanced_accuracy_mean": float(np.mean(bal_acc)),
        "balanced_accuracy_std": float(np.std(bal_acc)),
        "roc_auc_mean": float(np.mean(auc)),
        "roc_auc_std": float(np.std(auc)),
    }


def run_labeling(name: str, rows: list[dict[str, str]]) -> dict:
    y = np.array([row["declared_class"] == "PSORIASIS" for row in rows], dtype=int)
    groups = duplicate_groups(rows)
    result = {
        "labeling": name,
        "files": len(rows),
        "files_psoriasis": int(y.sum()),
        "files_normal": int(len(y) - y.sum()),
        "duplicate_groups": int(len(np.unique(groups))),
        "groups_psoriasis": int(len(np.unique(groups[y == 1]))),
        "groups_normal": int(len(np.unique(groups[y == 0]))),
    }
    for label, dims_only in (("dimensions_only", True), ("all_metadata", False)):
        result[label] = grouped_cv(metadata_features(rows, dims_only), y, groups)
    return result


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    inventory = AUDIT_DIR / "inventory.csv"
    if not inventory.is_file():
        print("[ERREUR] Lancez d'abord scripts/audit_dataset.py")
        return 1
    rows = [r for r in load_inventory(inventory)
            if not r["subcategory"].startswith(EXCLUDED_PREFIX)]

    labelings = {
        # Étiquettes du jeu telles quelles (après exclusions éthiques).
        "B_etiquettes_kaggle": rows,
        # PSORIASIS restreint aux formes de psoriasis (autres dermatoses retirées).
        "A_psoriasis_seul": [
            r for r in rows
            if r["declared_class"] == "NORMAL" or r["subcategory"].startswith("psoriasis")
        ],
    }
    results = [run_labeling(name, subset) for name, subset in labelings.items()]
    (AUDIT_DIR / "metadata_shortcut.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Manifeste SCIN, plis de validation croisée et étiquettes des tâches (amendements 07 et 08).

Module sans dépendance à PyTorch : partagé par les scripts d'expériences et de rapport.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from src.classification import merge_groups

CLASSES5 = ["psoriasis", "eczema", "lichen_planus", "pityriasis_rosea", "rosacea"]
CLASS_LABELS_EN = {
    "psoriasis": "Psoriasis", "eczema": "Eczema", "lichen_planus": "Lichen planus",
    "pityriasis_rosea": "Pityriasis rosea", "rosacea": "Rosacea", "other": "Other",
}


def load_manifest(root: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    """Images uniques (triées par nom de fichier) et liens entre cas partageant un fichier."""
    with (root / "selection.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    unique: dict[str, dict] = {}
    links: list[tuple[str, str]] = []
    for row in rows:
        first = unique.setdefault(row["image_file"], row)
        if first["case_id"] != row["case_id"]:
            links.append((first["case_id"], row["case_id"]))
    return [unique[k] for k in sorted(unique)], links


def case_groups(items: list[dict], links: list[tuple[str, str]]) -> np.ndarray:
    return merge_groups([i["case_id"] for i in items], links)


def make_folds(items: list[dict], groups: np.ndarray, n_folds: int = 5,
               seed: int = 0) -> np.ndarray:
    """Plis externes groupés par cas, stratifiés sur la classe à cinq modalités."""
    y5 = np.array([CLASSES5.index(i["study_class"]) for i in items])
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.full(len(items), -1, dtype=np.int64)
    for fold, (_, test) in enumerate(splitter.split(np.zeros(len(items)), y5, groups)):
        folds[test] = fold
    return folds


def inner_train_val_split(train_idx: np.ndarray, y: np.ndarray, groups: np.ndarray,
                          seed: int, fold: int, n_splits: int = 7
                          ) -> tuple[np.ndarray, np.ndarray]:
    """Validation interne (≈ 1/7 des cas d'apprentissage, groupée et stratifiée)."""
    inner = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                 random_state=seed * 100 + fold)
    tr, va = next(inner.split(np.zeros(train_idx.size), y[train_idx], groups[train_idx]))
    return train_idx[tr], train_idx[va]


FIGURE_SAFE_PARTS = ("arm", "palm", "back_of_hand", "leg", "foot_top_or_side", "foot_sole")
FIGURE_EXCLUDED_PARTS = ("head_or_neck", "genitalia_or_groin", "buttocks", "torso_front",
                         "torso_back", "other")


def figure_eligible_cases(cases_csv: Path) -> set[str]:
    """Cas dont la localisation déclarée est un membre uniquement (jamais visage, tronc,
    zone intime ou « autre ») : seuls candidats pour une figure publiée."""
    eligible: set[str] = set()
    with cases_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            safe = any(row.get(f"body_parts_{p}") == "YES" for p in FIGURE_SAFE_PARTS)
            excluded = any(row.get(f"body_parts_{p}") == "YES" for p in FIGURE_EXCLUDED_PARTS)
            if safe and not excluded:
                eligible.add(row["case_id"])
    return eligible


def task_labels(items: list[dict], task: str) -> tuple[np.ndarray, list[str]]:
    """Étiquettes entières et noms de classes pour ``binary`` ou ``multiclass``."""
    if task == "binary":
        return (np.array([int(i["study_class"] == "psoriasis") for i in items]),
                ["other", "psoriasis"])
    if task == "multiclass":
        return np.array([CLASSES5.index(i["study_class"]) for i in items]), list(CLASSES5)
    raise ValueError(f"Tâche inconnue : {task}")

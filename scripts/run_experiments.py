"""Expériences de classification (tables de l'article), reproductibles.

Entrée : le CSV produit par ``scripts/extract_features.py``.

Tâches :
- ``binary`` : psoriasis contre les quatre autres classes réunies (tâche principale) ;
- ``multiclass`` : cinq classes (tâche secondaire).

Pour chaque tâche :
1. **modèles principaux** (SVM RBF, forêt aléatoire, k-NN, régression logistique)
   sur l'ensemble des descripteurs, validation croisée imbriquée groupée par cas,
   répétée avec plusieurs graines ;
2. **ablation par famille** de descripteurs (SVM et forêt aléatoire) ;
3. **référence « acquisition »** : descripteurs sans contenu cutané (type de prise de
   vue, dimensions, part du cadre occupée par la peau), pour détecter un raccourci ;
4. **test de permutation** (étiquettes permutées au niveau des cas) pour le meilleur
   modèle principal.

Toutes les métriques sont calculées **au niveau des cas** (moyenne des probabilités
des images d'un cas), avec intervalles de confiance à 95 % par bootstrap sur les cas.

Exemple (depuis ``psoriasis_surface_app``) :

    .venv\\Scripts\\python.exe -I scripts\\run_experiments.py ^
        --features outputs\\features\\scin_features.csv --out outputs\\experiments\\scin_v1
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classification import (  # noqa: E402
    MODEL_NAMES,
    balanced_accuracy_from_proba,
    bootstrap_ci,
    build_model,
    classification_metrics,
    merge_groups,
    nested_cross_validation,
    permutation_test,
    roc_auc,
)
from src.descriptors import feature_family  # noqa: E402
from src.utilities import library_versions  # noqa: E402

CLASSES = ["psoriasis", "eczema", "lichen_planus", "pityriasis_rosea", "rosacea"]
NON_FEATURE_COLUMNS = {
    "case_id", "image_file", "study_class", "shot_type", "efst", "monk_us", "label_weight",
    "status", "issue_codes", "skin_fraction", "skin_fallback", "lesion_percent",
    "body_fallback", "width", "height", "seconds", "error",
}
SHOT_TYPES = ["CLOSE_UP", "AT_AN_ANGLE", "AT_DISTANCE"]


def load_features(path: Path, min_weight: float) -> tuple[list[dict], list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["status"] != "ERREUR"]
    rows = [r for r in rows if float(r["label_weight"] or 0) >= min_weight]
    features = [c for c in rows[0] if c not in NON_FEATURE_COLUMNS]
    return rows, features


def matrix(rows: list[dict], columns: list[str]) -> np.ndarray:
    def number(value: str) -> float:
        return float(value) if value not in ("", None) else np.nan

    return np.array([[number(r[c]) for c in columns] for r in rows], dtype=np.float64)


def acquisition_matrix(rows: list[dict]) -> tuple[np.ndarray, list[str]]:
    names = [f"shot_{s}" for s in SHOT_TYPES] + ["width", "height", "aspect", "skin_fraction"]
    data = []
    for r in rows:
        w, h = float(r["width"]), float(r["height"])
        data.append([float(r["shot_type"] == s) for s in SHOT_TYPES]
                    + [w, h, w / h, float(r["skin_fraction"])])
    return np.array(data), names


def feature_sets(features: list[str]) -> dict[str, list[str]]:
    family = {f: feature_family(f) for f in features}
    texture = {"lbp", "glcm", "gabor"}
    sets = {
        "all": features,
        "color": [f for f in features if family[f] == "color"],
        "texture": [f for f in features if family[f] in texture],
        "lbp": [f for f in features if family[f] == "lbp"],
        "glcm": [f for f in features if family[f] == "glcm"],
        "gabor": [f for f in features if family[f] == "gabor"],
        "skin_region_only": [f for f in features if f.startswith("skin_")],
        "lesion_region_only": [f for f in features if not f.startswith("skin_")],
        "segmentation_derived": [f for f in features
                                 if family[f] in {"shape", "relative", "indicator"}],
    }
    return {name: cols for name, cols in sets.items() if cols}


def evaluate(x, y, groups, case_ids, classes, model, seed, n_jobs, n_boot) -> dict:
    start = time.perf_counter()
    result = nested_cross_validation(x, y, groups, case_ids, classes, model, seed=seed,
                                     n_jobs=n_jobs)
    metrics = classification_metrics(result.case_true, result.case_proba, classes)
    metrics["balanced_accuracy_ci95"] = bootstrap_ci(
        result.case_true, result.case_proba, balanced_accuracy_from_proba, n_boot=n_boot,
        seed=seed)
    metrics["roc_auc_ci95"] = bootstrap_ci(result.case_true, result.case_proba, roc_auc,
                                           n_boot=n_boot, seed=seed)
    image_true = y
    metrics["image_level_balanced_accuracy"] = balanced_accuracy_from_proba(
        image_true, result.image_proba)
    metrics["best_params_per_fold"] = [
        {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in p.items()}
        for p in result.best_params
    ]
    metrics["seconds"] = round(time.perf_counter() - start, 1)
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Expériences de classification")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", default="binary,multiclass")
    parser.add_argument("--models", default=",".join(MODEL_NAMES))
    parser.add_argument("--ablation-models", default="svm_rbf,random_forest")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--min-weight", type=float, default=0.0)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rows, features = load_features(args.features, args.min_weight)
    case_ids = [r["case_id"] for r in rows]
    # Cas partageant un même fichier image (constaté à l'audit) : un seul groupe.
    shared: dict[str, str] = {}
    links = []
    for r in rows:
        other = shared.setdefault(r["image_file"], r["case_id"])
        if other != r["case_id"]:
            links.append((other, r["case_id"]))
    groups = merge_groups(case_ids, links)
    x_all = matrix(rows, features)
    x_acq, _ = acquisition_matrix(rows)
    sets = feature_sets(features)

    report: dict = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "features_file_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
        "library_versions": library_versions(),
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "n_images": len(rows),
        "n_cases": len(set(case_ids)),
        "n_groups": int(groups.max() + 1),
        "n_features": len(features),
        "feature_set_sizes": {k: len(v) for k, v in sets.items()},
        "qc_status_counts": {s: sum(r["status"] == s for r in rows)
                             for s in sorted({r["status"] for r in rows})},
        "tasks": {},
    }
    print(f"{report['n_images']} images, {report['n_cases']} cas, {len(features)} descripteurs")

    for task in args.tasks.split(","):
        if task == "binary":
            classes = ["other", "psoriasis"]
            y = np.array([int(r["study_class"] == "psoriasis") for r in rows])
        elif task == "multiclass":
            classes = CLASSES
            y = np.array([CLASSES.index(r["study_class"]) for r in rows])
        else:
            raise SystemExit(f"Tâche inconnue : {task}")
        counts = {c: {"cases": len({case_ids[i] for i in np.flatnonzero(y == k)}),
                      "images": int((y == k).sum())} for k, c in enumerate(classes)}
        task_report: dict = {"classes": classes, "counts": counts, "main": {},
                             "ablation": {}, "acquisition_baseline": {}}
        print(f"\n=== Tâche {task} : {counts}")

        for model in args.models.split(","):
            runs = [evaluate(x_all, y, groups, case_ids, classes, model, seed, args.n_jobs,
                             args.bootstrap) for seed in range(args.repeats)]
            bal = [r["balanced_accuracy"] for r in runs]
            auc = [r["roc_auc"] for r in runs if r["roc_auc"] is not None]
            task_report["main"][model] = {
                "runs": runs,
                "balanced_accuracy_mean": float(np.mean(bal)),
                "balanced_accuracy_sd": float(np.std(bal, ddof=1)) if len(bal) > 1 else 0.0,
                "roc_auc_mean": float(np.mean(auc)) if auc else None,
            }
            print(f"  {model:14s} bal.acc = {np.mean(bal):.3f} ± {np.std(bal):.3f}   "
                  f"AUC = {np.mean(auc) if auc else float('nan'):.3f}   "
                  f"IC95 (graine 0) = {runs[0]['balanced_accuracy_ci95']}")

        for name, cols in sets.items():
            if name == "all":
                continue
            idx = [features.index(c) for c in cols]
            for model in args.ablation_models.split(","):
                res = evaluate(x_all[:, idx], y, groups, case_ids, classes, model, 0,
                               args.n_jobs, args.bootstrap)
                task_report["ablation"].setdefault(name, {})[model] = res
                print(f"  ablation {name:22s} {model:14s} bal.acc = "
                      f"{res['balanced_accuracy']:.3f}  AUC = {res['roc_auc']}")

        for model in args.ablation_models.split(","):
            res = evaluate(x_acq, y, groups, case_ids, classes, model, 0, args.n_jobs,
                           args.bootstrap)
            task_report["acquisition_baseline"][model] = res
            print(f"  référence acquisition {model:14s} bal.acc = "
                  f"{res['balanced_accuracy']:.3f}  AUC = {res['roc_auc']}")

        best_model = max(task_report["main"],
                         key=lambda m: task_report["main"][m]["balanced_accuracy_mean"])
        if args.permutations > 0:
            params = task_report["main"][best_model]["runs"][0]["best_params_per_fold"]
            estimator, _ = build_model(best_model)
            # Hyperparamètres fixés au choix le plus fréquent des plis (graine 0).
            most_common = max(({json.dumps(p, sort_keys=True): p for p in params}).values(),
                              key=lambda p: params.count(p))
            estimator.set_params(**most_common)
            observed = task_report["main"][best_model]["runs"][0]["balanced_accuracy"]
            perm = permutation_test(x_all, y, groups, case_ids, estimator, len(classes),
                                    observed=observed, n_permutations=args.permutations,
                                    n_jobs=args.n_jobs)
            perm.update({"model": best_model, "fixed_params": most_common})
            task_report["permutation_test"] = perm
            print(f"  permutation ({best_model}) : p = {perm['p_value']:.4f}, "
                  f"moyenne nulle = {perm['null_mean']:.3f}")
        report["tasks"][task] = task_report

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    print(f"\nRésultats : {args.out / 'results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

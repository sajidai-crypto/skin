"""Comparaison de backbones sur SCIN (amendement 08) — reproductible et reprenable.

Régimes, tous évalués sur les **mêmes plis** (validation croisée à 5 plis groupée
par cas, stratifiée sur la classe à cinq modalités) :

- ``handcrafted`` : descripteurs faits main (amendement 07) + SVM RBF et forêt aléatoire ;
- ``probe`` : backbone figé (poids ImageNet) + régression logistique ;
- ``finetune`` : fine-tuning complet de chaque backbone.

Tâches : ``binary`` (psoriasis contre les autres) et ``multiclass`` (cinq classes).
Toutes les métriques sont au niveau du cas, avec IC à 95 % par bootstrap.

Chaque pli de fine-tuning est enregistré dès qu'il est terminé
(``runs/<tâche>/finetune/<backbone>/seed<k>/fold<f>.npz``) : une exécution
interrompue reprend là où elle s'est arrêtée.

Exemple (depuis ``psoriasis_surface_app``) :

    .venv\\Scripts\\python.exe -I scripts\\run_backbones.py --out outputs\\backbones\\v1
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch  # noqa: E402

from src.backbones import (  # noqa: E402
    BACKBONES,
    as_feature_extractor,
    build_model,
    count_gflops,
    count_parameters,
    head_parameters,
    time_inference,
)
from src.classification import (  # noqa: E402
    aggregate_cases,
    balanced_accuracy_from_proba,
    bootstrap_ci,
    classification_metrics,
    nested_cross_validation,
    paired_bootstrap_difference,
    prior_adjusted,
    roc_auc,
)
from src.deep_data import (  # noqa: E402
    CachedImageDataset,
    build_image_cache,
    eval_transform,
    load_cache,
    save_cache,
    train_transform,
)
from src.deep_training import (  # noqa: E402
    TrainConfig,
    class_weights,
    extract_features,
    predict_proba,
    set_seed,
    train_model,
)
from src.scin_dataset import (  # noqa: E402
    case_groups,
    inner_train_val_split,
    load_manifest,
    make_folds,
    task_labels,
)
from src.utilities import library_versions  # noqa: E402

HANDCRAFTED_MODELS = ("svm_rbf", "random_forest")
NON_FEATURE_COLUMNS = {
    "case_id", "image_file", "study_class", "shot_type", "efst", "monk_us", "label_weight",
    "status", "issue_codes", "skin_fraction", "skin_fallback", "lesion_percent",
    "body_fallback", "width", "height", "seconds", "error",
}


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def summarize(case_ids: list[str], y: np.ndarray, proba: np.ndarray, prior: np.ndarray,
              classes: list[str], n_boot: int) -> dict:
    """Métriques au niveau du cas, après la règle de décision à classes équiprobables.

    La même règle (``prior_adjusted``) est appliquée à toutes les méthodes ; la version
    non ajustée de l'exactitude équilibrée est conservée pour transparence.
    """
    adjusted = prior_adjusted(proba, prior)
    _, case_true, case_proba = aggregate_cases(case_ids, y, adjusted)
    metrics = classification_metrics(case_true, case_proba, classes)
    metrics["balanced_accuracy_ci95"] = bootstrap_ci(case_true, case_proba,
                                                     balanced_accuracy_from_proba, n_boot)
    metrics["roc_auc_ci95"] = bootstrap_ci(case_true, case_proba, roc_auc, n_boot)
    metrics["image_level_balanced_accuracy"] = balanced_accuracy_from_proba(y, adjusted)
    _, _, case_raw = aggregate_cases(case_ids, y, proba)
    metrics["balanced_accuracy_unadjusted"] = balanced_accuracy_from_proba(case_true, case_raw)
    metrics["implied_prior_mean"] = [round(float(v), 4) for v in prior.mean(axis=0)]
    return metrics


# ---------------------------------------------------------------------------
# Régimes
# ---------------------------------------------------------------------------
def run_handcrafted(items, features_csv: Path, y, classes, groups, folds, case_ids,
                    n_jobs) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with features_csv.open(encoding="utf-8", newline="") as handle:
        rows = {r["image_file"]: r for r in csv.DictReader(handle)}
    columns = [c for c in next(iter(rows.values())) if c not in NON_FEATURE_COLUMNS]

    def value(v: str) -> float:
        return float(v) if v not in ("", None) else np.nan

    x = np.array([[value(rows[i["image_file"]][c]) for c in columns] for i in items])
    out = {}
    for model in HANDCRAFTED_MODELS:
        result = nested_cross_validation(x, y, groups, case_ids, classes, model,
                                         n_jobs=n_jobs, fold_ids=folds)
        out[f"handcrafted_{model}"] = (result.image_proba, result.image_prior)
    return out


def backbone_features(name: str, images, weights_dir: Path, cache_dir: Path,
                      device: torch.device) -> np.ndarray:
    path = cache_dir / f"{name}.npy"
    if path.exists():
        return np.load(path)
    model = as_feature_extractor(build_model(name, 2, weights_dir / f"{name}.pth"), name)
    model.to(device)
    dataset = CachedImageDataset(images, np.zeros(len(images), dtype=np.int64),
                                 np.arange(len(images)), eval_transform())
    feats = extract_features(model, dataset, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, feats)
    return feats


def run_finetune_fold(name, images, y, n_classes, groups, folds, fold, seed, config,
                      weights_dir: Path, device, run_path: Path
                      ) -> tuple[np.ndarray, np.ndarray]:
    """Probabilités du pli de test et prior implicite (moyenne des probabilités prédites
    sur la validation interne, tenue à l'écart de l'apprentissage)."""
    test = np.flatnonzero(folds == fold)
    if run_path.exists():
        with np.load(run_path) as data:
            if "prior" in data.files:
                return data["proba"], data["prior"]
        # Pli calculé avant l'ajout de la règle de décision : recalculé.
    train_idx, val_idx = inner_train_val_split(np.flatnonzero(folds != fold), y, groups,
                                               seed, fold)

    set_seed(seed)
    model = build_model(name, n_classes, weights_dir / f"{name}.pth")
    weights = class_weights(y[train_idx], n_classes)
    result = train_model(
        model, head_parameters(model, name),
        CachedImageDataset(images, y, train_idx, train_transform()),
        CachedImageDataset(images, y, val_idx, eval_transform()),
        y[val_idx], weights, config, device, seed=seed,
    )
    proba = predict_proba(model, CachedImageDataset(images, y, test, eval_transform()), device)
    val_proba = predict_proba(model, CachedImageDataset(images, y, val_idx, eval_transform()),
                              device)
    prior = val_proba.mean(axis=0)
    run_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(run_path, proba=proba, test=test, val_proba=val_proba, val_idx=val_idx,
             prior=prior)
    run_path.with_suffix(".json").write_text(json.dumps({
        "best_epoch": result.best_epoch,
        "best_val_balanced_accuracy": result.best_val_balanced_accuracy,
        "seconds": result.seconds, "n_train": int(train_idx.size), "n_val": int(val_idx.size),
        "n_test": int(test.size), "history": result.history,
    }, indent=1), encoding="utf-8")
    print(f"      pli {fold} : meilleure époque {result.best_epoch}, "
          f"val bal.acc {result.best_val_balanced_accuracy:.3f}, {result.seconds:.0f} s",
          flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return proba, prior


# ---------------------------------------------------------------------------
# Programme principal
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Comparaison de backbones sur SCIN")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT.parent / "scin")
    parser.add_argument("--cache", type=Path,
                        default=PROJECT_ROOT / "outputs" / "cache" / "scin_256.npz")
    parser.add_argument("--weights-dir", type=Path,
                        default=PROJECT_ROOT / "models" / "pretrained")
    parser.add_argument("--features", type=Path,
                        default=PROJECT_ROOT / "outputs" / "features" / "scin_features.csv")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", default="binary,multiclass")
    parser.add_argument("--backbones", default=",".join(BACKBONES))
    parser.add_argument("--regimes", default="handcrafted,probe,finetune")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items, links = load_manifest(args.root)
    image_files = [i["image_file"] for i in items]
    case_ids = [i["case_id"] for i in items]
    groups = case_groups(items, links)
    folds = make_folds(items, groups, args.folds)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "folds.json").write_text(json.dumps(dict(zip(image_files, folds.tolist(),
                                                             strict=True))), encoding="utf-8")

    if args.cache.exists():
        images, cached_files = load_cache(args.cache)
        if cached_files != image_files:
            raise SystemExit("Le cache d'images ne correspond pas au manifeste : supprimez-le.")
    else:
        print("Construction du cache d'images 256 × 256…", flush=True)
        images = build_image_cache([args.root / "images" / f for f in image_files])
        save_cache(args.cache, images, image_files)
    print(f"{len(items)} images, {len(set(case_ids))} cas, {int(groups.max()) + 1} groupes, "
          f"appareil : {device} "
          f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    regimes = args.regimes.split(",")
    backbones = args.backbones.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]
    config = TrainConfig(epochs=args.epochs, batch_size=args.batch_size)
    summary: dict = {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "library_versions": {**library_versions(), "torch": torch.__version__},
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "settings": {k: str(v) for k, v in vars(args).items()},
        "train_config": config.model_dump(),
        "n_images": len(items), "n_cases": len(set(case_ids)),
        "fold_sizes_images": np.bincount(folds).tolist(),
        "tasks": {}, "costs": {},
    }

    for task in args.tasks.split(","):
        y, classes = task_labels(items, task)
        print(f"\n=== Tâche {task}")
        predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        cached_dir = args.out / "runs" / task
        cached_dir.mkdir(parents=True, exist_ok=True)
        if "handcrafted" in regimes:
            cache = cached_dir / "handcrafted_v2.npz"
            if cache.exists():
                with np.load(cache) as data:
                    predictions.update({k: (data[k], data[f"{k}__prior"]) for k in data.files
                                        if not k.endswith("__prior")})
            else:
                start = time.perf_counter()
                hand = run_handcrafted(items, args.features, y, classes, groups, folds,
                                       case_ids, args.n_jobs)
                np.savez(cache, **{k: v[0] for k, v in hand.items()},
                         **{f"{k}__prior": v[1] for k, v in hand.items()})
                predictions.update(hand)
                print(f"  descripteurs faits main : {time.perf_counter() - start:.0f} s")
        if "probe" in regimes:
            for name in backbones:
                cache = cached_dir / f"probe_{name}_v2.npz"
                if cache.exists():
                    with np.load(cache) as data:
                        predictions[f"probe_{name}"] = (data["proba"], data["prior"])
                    continue
                feats = backbone_features(name, images, args.weights_dir,
                                          args.out / "features", device)
                result = nested_cross_validation(feats, y, groups, case_ids, classes, "logreg",
                                                 n_jobs=args.n_jobs, fold_ids=folds)
                np.savez(cache, proba=result.image_proba, prior=result.image_prior)
                predictions[f"probe_{name}"] = (result.image_proba, result.image_prior)
                print(f"  sonde linéaire {name} : fait", flush=True)
        if "finetune" in regimes:
            for name in backbones:
                for seed in seeds:
                    print(f"  fine-tuning {name}, graine {seed}", flush=True)
                    proba = np.zeros((len(items), len(classes)))
                    prior = np.zeros((len(items), len(classes)))
                    for fold in range(args.folds):
                        run_path = (args.out / "runs" / task / "finetune" / name / f"seed{seed}"
                                    / f"fold{fold}.npz")
                        fold_proba, fold_prior = run_finetune_fold(
                            name, images, y, len(classes), groups, folds, fold, seed, config,
                            args.weights_dir, device, run_path)
                        proba[folds == fold] = fold_proba
                        prior[folds == fold] = fold_prior
                    predictions[f"finetune_{name}_seed{seed}"] = (proba, prior)

        # predictions_<tâche>.npz : probabilités APRÈS la règle de décision (utilisées par le
        # rapport) ; les probabilités brutes et les priors implicites sont conservés à part.
        adjusted = {k: prior_adjusted(p, m) for k, (p, m) in predictions.items()}
        np.savez(args.out / f"predictions_{task}.npz", **adjusted)
        np.savez(args.out / f"predictions_{task}_raw.npz",
                 **{k: p for k, (p, _) in predictions.items()})
        np.savez(args.out / f"predictions_{task}_prior.npz",
                 **{k: m for k, (_, m) in predictions.items()})
        task_summary = {"classes": classes, "decision_rule": "prior-adjusted (equal priors)",
                        "results": {}, "paired_vs_best": {}}
        for key, (proba, prior) in predictions.items():
            task_summary["results"][key] = summarize(case_ids, y, proba, prior, classes,
                                                     args.bootstrap)
            m = task_summary["results"][key]
            print(f"  {key:34s} bal.acc = {m['balanced_accuracy']:.3f} "
                  f"[{m['balanced_accuracy_ci95'][0]:.3f}, {m['balanced_accuracy_ci95'][1]:.3f}]"
                  f"  AUC = {m['roc_auc'] if m['roc_auc'] is None else round(m['roc_auc'], 3)}")
        if predictions:
            best = max(task_summary["results"],
                       key=lambda k: task_summary["results"][k]["balanced_accuracy"])
            _, case_true, best_case = aggregate_cases(case_ids, y, adjusted[best])
            for key, proba in adjusted.items():
                if key == best:
                    continue
                _, _, other_case = aggregate_cases(case_ids, y, proba)
                task_summary["paired_vs_best"][key] = paired_bootstrap_difference(
                    case_true, best_case, other_case, balanced_accuracy_from_proba,
                    n_boot=args.bootstrap)
            task_summary["best"] = best
        summary["tasks"][task] = task_summary

    for name in backbones:
        model = build_model(name, 2, None)
        gflops = count_gflops(model)
        summary["costs"][name] = {
            "label": BACKBONES[name].label, "family": BACKBONES[name].family,
            "params_million": round(count_parameters(model) / 1e6, 2),
            "gflops_224": round(gflops, 2),
            # Convention de la littérature et de torchvision : multiplications-additions.
            "gmacs_224": round(gflops / 2, 2),
            "inference_ms_per_image": round(time_inference(model, device), 3),
            "device": summary["device"],
        }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    print(f"\nRésumé : {args.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

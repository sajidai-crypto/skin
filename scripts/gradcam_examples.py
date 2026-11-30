"""Qualitative Grad-CAM figure (task: psoriasis vs. others) for one backbone and one fold.

The model is trained with the exact recipe of ``run_backbones.py`` (same folds, same
inner validation split, same seed) on the training part of ``--fold``, then applied to
the held-out fold. Examples are drawn **only from cases whose self-reported body site
is a limb** (never head/neck, trunk, genital/groin, buttocks or "other"), and every
selected image must still be inspected visually before publication.

Selected examples: true positives, false negatives and false positives (honest view of
failures). Output: ``<run>/report/fig_gradcam.pdf/.png`` and ``gradcam_selection.csv``.

Example (from ``psoriasis_surface_app``):

    .venv\\Scripts\\python.exe -I scripts\\gradcam_examples.py --run outputs\\backbones\\v1 ^
        --backbone efficientnet_b0
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from src.backbones import BACKBONES, build_model, head_parameters  # noqa: E402
from src.classification import prior_adjusted  # noqa: E402
from src.deep_data import (  # noqa: E402
    CachedImageDataset,
    eval_transform,
    load_cache,
    train_transform,
)
from src.deep_training import (  # noqa: E402
    TrainConfig,
    class_weights,
    predict_proba,
    set_seed,
    train_model,
)
from src.gradcam import GradCAM, overlay  # noqa: E402
from src.scin_dataset import (  # noqa: E402
    case_groups,
    figure_eligible_cases,
    inner_train_val_split,
    load_manifest,
    task_labels,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Grad-CAM examples")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT.parent / "scin")
    parser.add_argument("--cache", type=Path,
                        default=PROJECT_ROOT / "outputs" / "cache" / "scin_256.npz")
    parser.add_argument("--weights-dir", type=Path,
                        default=PROJECT_ROOT / "models" / "pretrained")
    parser.add_argument("--backbone", default="resnet50", choices=list(BACKBONES))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-kind", type=int, default=2)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items, links = load_manifest(args.root)
    files = [i["image_file"] for i in items]
    fold_map = json.loads((args.run / "folds.json").read_text(encoding="utf-8"))
    folds = np.array([fold_map[f] for f in files])
    groups = case_groups(items, links)
    y, _ = task_labels(items, "binary")
    images, cached_files = load_cache(args.cache)
    if cached_files != files:
        raise SystemExit("Image cache does not match the manifest.")

    out_dir = args.run / "gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / f"{args.backbone}_fold{args.fold}_seed{args.seed}.pt"
    model = build_model(args.backbone, 2, args.weights_dir / f"{args.backbone}.pth")
    train_idx, val_idx = inner_train_val_split(np.flatnonzero(folds != args.fold), y,
                                               groups, args.seed, args.fold)
    if model_path.exists():
        model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    else:
        set_seed(args.seed)
        result = train_model(
            model, head_parameters(model, args.backbone),
            CachedImageDataset(images, y, train_idx, train_transform()),
            CachedImageDataset(images, y, val_idx, eval_transform()),
            y[val_idx], class_weights(y[train_idx], 2), TrainConfig(), device,
            seed=args.seed)
        torch.save(model.state_dict(), model_path)
        print(f"trained: best epoch {result.best_epoch}, {result.seconds:.0f} s")
    model.to(device)

    test = np.flatnonzero(folds == args.fold)
    raw = predict_proba(model, CachedImageDataset(images, y, test, eval_transform()), device)
    # Même règle de décision que l'évaluation : prior implicite = moyenne des probabilités
    # sur la validation interne (jamais le pli de test).
    val_proba = predict_proba(model, CachedImageDataset(images, y, val_idx, eval_transform()),
                              device)
    proba = prior_adjusted(raw, val_proba.mean(axis=0))
    pred = proba.argmax(axis=1)
    stored = (args.run / "runs" / "binary" / "finetune" / args.backbone / f"seed{args.seed}"
              / f"fold{args.fold}.npz")
    if stored.exists():
        # Le réentraînement sur GPU n'est pas bit à bit identique : on mesure l'accord avec
        # le modèle évalué dans le tableau (même pli, même graine, même recette).
        with np.load(stored) as data:
            ref = prior_adjusted(data["proba"], data["prior"])
        agreement = float((ref.argmax(axis=1) == pred).mean())
        corr = float(np.corrcoef(ref[:, 1], proba[:, 1])[0, 1])
        print(f"agreement with evaluated model: decisions {agreement:.3f}, "
              f"correlation of p(psoriasis) {corr:.3f}")
    eligible = figure_eligible_cases(args.root / "metadata" / "scin_cases.csv")
    kinds = {"TP": (1, 1), "FN": (1, 0), "FP": (0, 1)}
    chosen = []
    for kind, (truth, predicted) in kinds.items():
        pool = [k for k in range(test.size)
                if y[test[k]] == truth and pred[k] == predicted
                and items[test[k]]["case_id"] in eligible]
        # Exemples les plus nets de chaque catégorie (probabilité de psoriasis extrême).
        pool.sort(key=lambda k: -proba[k, 1] if predicted == 1 else proba[k, 1])
        seen_cases: set[str] = set()
        for k in pool:
            case = items[test[k]]["case_id"]
            if case in seen_cases:
                continue
            seen_cases.add(case)
            chosen.append((kind, test[k], float(proba[k, 1])))
            if len(seen_cases) >= args.per_kind:
                break

    cam = GradCAM(model.float(), args.backbone)
    transform = eval_transform()
    panels = []
    for kind, index, p in chosen:
        x = transform(images[index]).unsqueeze(0).to(device)
        heat = cam(x, class_index=1)
        rgb = cv2.resize(images[index], (224, 224), interpolation=cv2.INTER_AREA)
        panels.append((kind, p, rgb, overlay(rgb, heat)))
    cam.remove()

    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 7, "savefig.dpi": 300, "savefig.bbox": "tight"})
    n = max(len(panels), 1)
    gap = 0.04                                   # espace entre vignettes (fraction)
    width = 4.8 / (n + gap * (n - 1))            # vignettes carrées, largeur LNCS
    fig, axes = plt.subplots(2, n, figsize=(4.8, 2 * width * (1 + gap / 2) + 0.2),
                             squeeze=False, gridspec_kw={"wspace": gap, "hspace": gap})
    for col, (kind, p, rgb, mixed) in enumerate(panels):
        axes[0, col].imshow(rgb)
        axes[1, col].imshow(mixed)
        axes[0, col].set_title(f"{kind}, p = {p:.2f}", fontsize=7, pad=2)
        for row in range(2):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            axes[row, col].spines[:].set_visible(False)
    axes[0, 0].set_ylabel("Image", fontsize=7)
    axes[1, 0].set_ylabel("Grad-CAM", fontsize=7)
    report_dir = args.run / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(report_dir / "fig_gradcam.pdf")
    fig.savefig(report_dir / "fig_gradcam.png")
    plt.close(fig)
    with (report_dir / "gradcam_selection.csv").open("w", encoding="utf-8", newline="") as h:
        writer = csv.writer(h)
        writer.writerow(["kind", "case_id", "image_file", "study_class", "p_psoriasis",
                         "backbone", "fold", "seed"])
        for kind, index, p in chosen:
            writer.writerow([kind, items[index]["case_id"], files[index],
                             items[index]["study_class"], round(p, 4), args.backbone,
                             args.fold, args.seed])
    print(f"{len(chosen)} examples -> {report_dir / 'fig_gradcam.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Manifeste SCIN, plis partagés et rapport (tables et figures) sur données simulées."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.classification import aggregate_cases, classification_metrics
from src.scin_dataset import CLASSES5, case_groups, load_manifest, make_folds, task_labels

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "report_backbones.py"
_spec = importlib.util.spec_from_file_location("report_backbones", _SCRIPT)
report = importlib.util.module_from_spec(_spec)
sys.modules["report_backbones"] = report
_spec.loader.exec_module(report)


def _fake_root(tmp_path: Path, n_cases: int = 60) -> Path:
    root = tmp_path / "scin"
    root.mkdir()
    with (root / "selection.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "image_path", "image_file", "shot_type", "study_class",
                         "scin_label", "label_weight", "efst", "monk_us", "monk_india"])
        for c in range(n_cases):
            cls = CLASSES5[c % 5]
            for k in range(2):
                writer.writerow([f"c{c}", "", f"img{c:03d}_{k}.png", "CLOSE_UP", cls, cls,
                                 "1.0", "", "", ""])
        # Fichier partagé par deux cas (anomalie réelle de SCIN) : un seul exemplaire gardé.
        writer.writerow(["c1", "", "img000_0.png", "CLOSE_UP", "eczema", "eczema", "1.0",
                         "", "", ""])
    return root


def test_manifest_folds_and_labels(tmp_path):
    items, links = load_manifest(_fake_root(tmp_path))
    assert len(items) == 120 and links == [("c0", "c1")]
    groups = case_groups(items, links)
    assert groups[0] == groups[2]                         # c0 et c1 réunis
    folds = make_folds(items, groups, 5)
    assert set(folds.tolist()) == set(range(5))
    for g in np.unique(groups):                           # un groupe = un seul pli
        assert np.unique(folds[groups == g]).size == 1
    y, classes = task_labels(items, "binary")
    assert classes == ["other", "psoriasis"] and y.sum() == 24
    with pytest.raises(ValueError):
        task_labels(items, "regression")


def _fake_run(tmp_path: Path, root: Path) -> Path:
    items, _ = load_manifest(root)
    case_ids = [i["case_id"] for i in items]
    rng = np.random.default_rng(0)
    run = tmp_path / "run"
    run.mkdir()
    summary = {"tasks": {}, "costs": {
        name: {"label": name, "family": "x", "params_million": p, "gflops_224": g,
               "inference_ms_per_image": 0.5}
        for name, p, g in [("resnet50", 23.5, 8.2), ("densenet121", 7.0, 5.7),
                           ("efficientnet_b0", 4.0, 0.8), ("vit_b_16", 85.8, 35.1)]}}
    for task in ("binary", "multiclass"):
        y, classes = task_labels(items, task)
        predictions, results = {}, {}
        keys = (["handcrafted_svm_rbf", "handcrafted_random_forest"]
                + [f"probe_{b}" for b in report.BACKBONE_ORDER]
                + [f"finetune_{b}_seed{s}" for b in report.BACKBONE_ORDER for s in (0, 1)])
        for strength, key in enumerate(keys):
            logits = rng.normal(0, 1, (len(y), len(classes)))
            logits[np.arange(len(y)), y] += 0.2 * strength
            proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            predictions[key] = proba
            _, truth, case_proba = aggregate_cases(case_ids, y, proba)
            metrics = classification_metrics(truth, case_proba, classes)
            metrics["balanced_accuracy_ci95"] = (0.4, 0.9)
            metrics["roc_auc_ci95"] = (0.5, 0.95)
            results[key] = metrics
        np.savez(run / f"predictions_{task}.npz", **predictions)
        best = max(results, key=lambda k: results[k]["balanced_accuracy"])
        paired = {k: {"difference": 0.1, "ci95": (0.0, 0.2), "p_value": 0.04}
                  for k in results if k != best}
        summary["tasks"][task] = {"classes": classes, "results": results,
                                  "paired_vs_best": paired, "best": best}
    (run / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return run


def test_report_outputs(tmp_path):
    root = _fake_root(tmp_path)
    run = _fake_run(tmp_path, root)
    assert report.main(["--run", str(run), "--root", str(root), "--bootstrap", "50",
                        "--n-jobs", "1"]) == 0
    out = run / "report"
    for name in ("table_binary.tex", "table_binary.md", "table_multiclass.tex",
                 "table_costs.tex", "paired_binary.md", "paired_binary.json",
                 "strata_binary.md", "fig_roc_binary.pdf", "fig_binary_summary.pdf",
                 "fig_confusion_multiclass.pdf", "fig_roc_binary.png", "report_summary.json"):
        assert (out / name).exists(), name
    table = (out / "table_binary.md").read_text(encoding="utf-8")
    assert "ResNet-50 (fine-tuned)" in table and "Hand-crafted + SVM (RBF)" in table
    assert "±" in table                                   # plusieurs graines : moyenne ± SD
    tex = (out / "table_binary.tex").read_text(encoding="utf-8")
    assert r"\toprule" in tex and "over 2 seeds" in tex
    paired = json.loads((out / "paired_binary.json").read_text(encoding="utf-8"))
    assert len(paired["finetune_vs_probe"]) == 4
    assert len(paired["deep_vs_best_handcrafted"]) == 8
    assert all("p_holm" in r["bal"] for r in paired["best_vs_others"])
    digest = json.loads((out / "report_summary.json").read_text(encoding="utf-8"))
    ft = digest["tasks"]["binary"]["methods"]["ResNet-50 (fine-tuned)"]
    assert ft["n_seeds"] == 2 and ft["bal_sd"] is not None
    assert 0.0 <= ft["bal_ci"][0] <= ft["bal_ci"][1] <= 1.0


def test_parse_key():
    assert report.parse_key("finetune_vit_b_16_seed2") == ("finetune", "vit_b_16", 2)
    assert report.parse_key("probe_resnet50") == ("probe", "resnet50", None)
    assert report.parse_key("handcrafted_svm_rbf") == ("handcrafted", "svm_rbf", None)

"""Test de fumée du script d'expériences sur un petit fichier de descripteurs simulé."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_experiments.py"
_spec = importlib.util.spec_from_file_location("run_experiments", _SCRIPT)
experiments = importlib.util.module_from_spec(_spec)
sys.modules["run_experiments"] = experiments
_spec.loader.exec_module(experiments)

FEATURES = ["lesion_detected", "skin_color_L_mean", "skin_glcm_d1_contrast",
            "lesion_lbp_r1_00", "lesion_shape_fraction", "lesion_relative_z_a"]


def _write_features(path: Path, n_cases: int = 50) -> None:
    rng = np.random.default_rng(0)
    classes = experiments.CLASSES
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["case_id", "image_file", "study_class", "shot_type", "efst",
                         "monk_us", "label_weight", "status", "issue_codes", "skin_fraction",
                         "skin_fallback", "lesion_percent", "body_fallback", "width", "height",
                         "seconds", "error", *FEATURES])
        for c in range(n_cases):
            cls = classes[c % len(classes)]
            for k in range(2):
                signal = classes.index(cls)
                values = rng.normal(signal, 0.5, len(FEATURES))
                writer.writerow([f"c{c}", f"c{c}_{k}.png", cls, "CLOSE_UP", "", "", "0.8",
                                 "VALIDE", "", "0.7", "0", "3.0", "", "800", "1000", "1.0", "",
                                 *values])
        writer.writerow(["x", "x.png", "psoriasis", "CLOSE_UP", "", "", "1.0", "ERREUR", "",
                         "", "", "", "", "", "", "", "erreur", *[""] * len(FEATURES)])


def test_run_experiments_smoke(tmp_path):
    features = tmp_path / "features.csv"
    _write_features(features)
    out = tmp_path / "exp"
    code = experiments.main([
        "--features", str(features), "--out", str(out), "--models", "logreg",
        "--ablation-models", "logreg", "--repeats", "1", "--permutations", "5",
        "--bootstrap", "50", "--n-jobs", "1",
    ])
    assert code == 0
    report = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert report["n_images"] == 100 and report["n_cases"] == 50   # ligne ERREUR exclue
    binary = report["tasks"]["binary"]
    assert binary["counts"]["psoriasis"]["cases"] == 10
    assert "logreg" in binary["main"] and "permutation_test" in binary
    assert {"color", "glcm", "segmentation_derived"} <= set(binary["ablation"])
    assert report["tasks"]["multiclass"]["main"]["logreg"]["balanced_accuracy_mean"] > 0.5

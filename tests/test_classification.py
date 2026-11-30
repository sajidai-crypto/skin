"""Protocole de classification : groupes, validation imbriquée, métriques, permutation.

Données entièrement simulées (gaussiennes), donc vérité connue.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.classification import (
    MODEL_NAMES,
    aggregate_cases,
    balanced_accuracy_from_proba,
    bootstrap_ci,
    build_model,
    classification_metrics,
    merge_groups,
    nested_cross_validation,
    permutation_test,
)


def _simulated(n_cases=60, images_per_case=2, shift=3.0, seed=0, n_features=6):
    """Cas binaires ; chaque cas a plusieurs images proches (effet « cas »)."""
    rng = np.random.default_rng(seed)
    case_ids, y, rows = [], [], []
    for c in range(n_cases):
        label = c % 2
        center = rng.normal(0, 1, n_features) + label * shift
        for _ in range(images_per_case):
            rows.append(center + rng.normal(0, 0.3, n_features))
            case_ids.append(f"c{c}")
            y.append(label)
    x = np.vstack(rows)
    x[0, 0] = np.nan                                   # valeur manquante : imputée
    return x, np.array(y), case_ids


def test_merge_groups():
    groups = merge_groups(["a", "a", "b", "c", "d"], links=[("b", "d")])
    assert groups[0] == groups[1]
    assert groups[2] == groups[4] != groups[3]
    assert sorted(set(groups.tolist())) == [0, 1, 2]


def test_aggregate_cases():
    proba = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]])
    cases, truth, agg = aggregate_cases(["x", "x", "y"], np.array([0, 0, 1]), proba)
    assert cases == ["x", "y"] and truth.tolist() == [0, 1]
    assert agg[0].tolist() == pytest.approx([0.7, 0.3])


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_nested_cv_learns_separable_data(model):
    x, y, case_ids = _simulated()
    groups = merge_groups(case_ids)
    result = nested_cross_validation(x, y, groups, case_ids, ["neg", "pos"], model,
                                     n_splits=4, inner_splits=3)
    metrics = classification_metrics(result.case_true, result.case_proba, ["neg", "pos"])
    assert metrics["balanced_accuracy"] >= 0.9 and metrics["roc_auc"] >= 0.9
    assert len(result.case_ids) == 60 and len(result.best_params) == 4
    assert not np.isnan(result.image_proba).any()


def test_random_labels_stay_near_chance():
    x, _, case_ids = _simulated(shift=0.0, seed=3)
    rng = np.random.default_rng(1)
    case_label = {c: int(rng.integers(0, 2)) for c in dict.fromkeys(case_ids)}
    y = np.array([case_label[c] for c in case_ids])
    result = nested_cross_validation(x, y, merge_groups(case_ids), case_ids, ["a", "b"],
                                     "logreg", n_splits=4, inner_splits=3)
    assert balanced_accuracy_from_proba(result.case_true, result.case_proba) < 0.75


def test_bootstrap_ci_brackets_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    proba = np.column_stack([1 - y * 0.7, y * 0.7]) + rng.uniform(0, 0.4, (200, 2))
    proba /= proba.sum(axis=1, keepdims=True)
    estimate = balanced_accuracy_from_proba(y, proba)
    low, high = bootstrap_ci(y, proba, balanced_accuracy_from_proba, n_boot=300)
    assert low <= estimate <= high


def test_permutation_test_detects_signal():
    x, y, case_ids = _simulated(n_cases=40)
    groups = merge_groups(case_ids)
    estimator, _ = build_model("logreg")
    result = permutation_test(x, y, groups, case_ids, estimator, 2, observed=1.0,
                              n_permutations=19)
    assert result["p_value"] == pytest.approx(0.05)
    assert result["null_mean"] < 0.75


def test_multiclass_metrics():
    y = np.array([0, 1, 2, 2])
    proba = np.eye(3)[[0, 1, 2, 1]]
    metrics = classification_metrics(y, proba, ["a", "b", "c"])
    assert metrics["recall_per_class"] == {"a": 1.0, "b": 1.0, "c": 0.5}
    assert metrics["confusion_matrix"][2] == [0, 1, 1]


def test_prior_adjusted_rule():
    from src.classification import prior_adjusted

    proba = np.array([[0.8, 0.2], [0.95, 0.05]])
    # Modèle calibré sur une prévalence de 10 % : 0.2 devient la classe positive.
    adjusted = prior_adjusted(proba, np.array([0.9, 0.1]))
    assert adjusted.argmax(axis=1).tolist() == [1, 0]
    assert np.allclose(adjusted.sum(axis=1), 1.0)
    # Prior implicite uniforme : décision inchangée.
    assert np.allclose(prior_adjusted(proba, np.array([0.5, 0.5])), proba)


def test_nested_cv_returns_implied_prior():
    x, y, case_ids = _simulated(n_cases=40)
    y = np.array([1 if (int(c[1:]) % 5 == 0) else 0 for c in case_ids])   # 20 % positifs
    result = nested_cross_validation(x, y, merge_groups(case_ids), case_ids, ["a", "b"],
                                     "random_forest", n_splits=4, inner_splits=3)
    assert result.image_prior.shape == (len(y), 2)
    assert not np.isnan(result.image_prior).any()
    assert np.allclose(result.image_prior.sum(axis=1), 1.0, atol=1e-6)


def test_shared_bootstrap_matches_bootstrap_ci():
    from src.classification import (
        bootstrap_indices,
        bootstrap_metric_runs,
        paired_bootstrap_difference,
        paired_difference_from_bootstrap,
    )

    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 120)
    p1 = np.clip(np.column_stack([1 - y, y]) * 0.6 + rng.uniform(0, 0.5, (120, 2)), 0, None)
    p1 /= p1.sum(axis=1, keepdims=True)
    p2 = rng.dirichlet([1, 1], 120)
    idx = bootstrap_indices(len(y), n_boot=200)
    boot1 = bootstrap_metric_runs(y, [p1], balanced_accuracy_from_proba, idx)
    assert tuple(np.percentile(boot1, (2.5, 97.5))) == pytest.approx(
        bootstrap_ci(y, p1, balanced_accuracy_from_proba, n_boot=200))
    boot2 = bootstrap_metric_runs(y, [p2], balanced_accuracy_from_proba, idx)
    shared = paired_difference_from_bootstrap(balanced_accuracy_from_proba(y, p1),
                                              balanced_accuracy_from_proba(y, p2), boot1, boot2)
    direct = paired_bootstrap_difference(y, p1, p2, balanced_accuracy_from_proba, n_boot=200)
    assert shared["difference"] == pytest.approx(direct["difference"])
    assert shared["ci95"] == pytest.approx(direct["ci95"])
    assert shared["p_value"] == pytest.approx(direct["p_value"])
    # Moyenne sur des répétitions : identique à la moyenne des courbes individuelles.
    both = bootstrap_metric_runs(y, [p1, p2], balanced_accuracy_from_proba, idx)
    assert np.allclose(both, (boot1 + boot2) / 2)


def test_holm_adjust():
    from src.classification import holm_adjust

    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.5])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert holm_adjust([0.6, 0.6]) == pytest.approx([1.0, 1.0])


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("deep_net")

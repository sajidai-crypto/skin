"""Classification traditionnelle et protocole d'évaluation — amendement 07 §4 et §10.

Principes (anti-fuite et anti-optimisme) :

- **unité statistique = le cas** : validation croisée externe groupée
  (``StratifiedGroupKFold``) ; deux images d'un même cas, ou deux images
  dupliquées, ne sont jamais réparties entre apprentissage et test ;
- **hyperparamètres choisis par validation croisée interne** (imbriquée), elle aussi
  groupée, sur les seules données d'apprentissage de chaque pli ;
- prédiction d'un cas = moyenne des probabilités de ses images ;
- métriques robustes au déséquilibre (exactitude équilibrée, F1 macro, AUC) avec
  **intervalles de confiance par bootstrap sur les cas** ;
- test de permutation des étiquettes (au niveau des cas) pour vérifier que la
  performance dépasse le hasard.

Modèles : SVM à noyau RBF, forêt aléatoire, k plus proches voisins, régression
logistique — précédés d'une imputation (médiane) et d'une standardisation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_NAMES = ("svm_rbf", "random_forest", "knn", "logreg")
MODEL_LABELS = {
    "svm_rbf": "SVM (RBF)",
    "random_forest": "Random forest",
    "knn": "k-NN",
    "logreg": "Logistic regression",
}


def build_model(name: str, seed: int = 0) -> tuple[Pipeline, dict[str, list]]:
    """Pipeline (imputation → standardisation → classifieur) et grille d'hyperparamètres."""
    if name == "svm_rbf":
        # Probabilités par calibration sigmoïde (Platt) sur les données d'apprentissage
        # seulement ; remplace SVC(probability=True), déprécié dans scikit-learn 1.9.
        clf = CalibratedClassifierCV(
            SVC(kernel="rbf", class_weight="balanced", random_state=seed),
            method="sigmoid", cv=3, ensemble=False,
        )
        grid = {"clf__estimator__C": [0.1, 1.0, 10.0],
                "clf__estimator__gamma": ["scale", 0.01, 0.001]}
    elif name == "random_forest":
        clf = RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                     random_state=seed, n_jobs=1)
        grid = {"clf__max_features": ["sqrt", 0.2], "clf__min_samples_leaf": [1, 5]}
    elif name == "knn":
        clf = KNeighborsClassifier(weights="distance")
        grid = {"clf__n_neighbors": [5, 15, 31]}
    elif name == "logreg":
        clf = LogisticRegression(class_weight="balanced", max_iter=5000)
        grid = {"clf__C": [0.01, 0.1, 1.0]}
    else:
        raise ValueError(f"Modèle inconnu : {name}")
    pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("clf", clf),
    ])
    return pipeline, grid


def merge_groups(case_ids: Sequence[str], links: Sequence[tuple[str, str]] = ()) -> np.ndarray:
    """Groupes de validation croisée : un groupe par cas, fusionnés par ``links``.

    ``links`` contient des paires de cas à garder ensemble (p. ex. deux cas qui
    partagent une image dupliquée). Union-find, résultat en entiers 0…G−1.
    """
    parent: dict[str, str] = {c: c for c in case_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    roots: dict[str, int] = {}
    return np.array([roots.setdefault(find(c), len(roots)) for c in case_ids], dtype=np.int64)


@dataclass
class CVResult:
    """Prédictions hors pli (images et cas) d'une validation croisée imbriquée."""

    model: str
    classes: list[str]
    image_proba: np.ndarray                 # (n_images, n_classes)
    case_ids: list[str]                     # ordre des cas agrégés
    case_true: np.ndarray                   # indices de classe
    case_proba: np.ndarray                  # (n_cases, n_classes)
    best_params: list[dict] = field(default_factory=list)
    # Répartition moyenne prédite par le modèle de chaque pli, estimée hors pli sur ses
    # données d'apprentissage (une ligne par image, identique dans un pli).
    image_prior: np.ndarray | None = None

    @property
    def case_pred(self) -> np.ndarray:
        return self.case_proba.argmax(axis=1)


def prior_adjusted(proba: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Règle de décision à classes équiprobables (Saerens et al., 2002).

    p'_c ∝ p_c / m_c, où m_c est la probabilité moyenne que le modèle attribue à la
    classe c sur des données **d'apprentissage tenues à l'écart** (son « prior implicite »).
    Pour un modèle calibré sur la prévalence, cela compense le déséquilibre des classes ;
    pour un modèle déjà entraîné avec des poids de classe (prior implicite ≈ uniforme),
    l'effet est faible. ``prior`` : vecteur (n_classes) ou matrice (n, n_classes).
    """
    adjusted = proba / np.clip(prior, 1e-6, None)
    totals = adjusted.sum(axis=1, keepdims=True)
    return np.divide(adjusted, totals, out=np.full_like(adjusted, 1.0 / proba.shape[1]),
                     where=totals > 0)


def aggregate_cases(case_ids: Sequence[str], y: np.ndarray, proba: np.ndarray
                    ) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Moyenne des probabilités par cas (l'étiquette d'un cas est unique)."""
    order: dict[str, list[int]] = {}
    for index, case in enumerate(case_ids):
        order.setdefault(case, []).append(index)
    cases = list(order)
    case_true = np.array([y[order[c][0]] for c in cases])
    case_proba = np.vstack([proba[order[c]].mean(axis=0) for c in cases])
    return cases, case_true, case_proba


def nested_cross_validation(
    x: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    case_ids: Sequence[str],
    classes: list[str],
    model: str,
    n_splits: int = 5,
    inner_splits: int = 3,
    seed: int = 0,
    n_jobs: int = 1,
    fold_ids: np.ndarray | None = None,
) -> CVResult:
    """Validation croisée externe groupée et stratifiée, hyperparamètres par CV interne groupée.

    ``fold_ids`` (facultatif) impose les plis externes (indice de pli par échantillon),
    afin que plusieurs modèles soient comparés sur **exactement** les mêmes plis.
    """
    pipeline, grid = build_model(model, seed)
    if fold_ids is not None:
        splits = [(np.flatnonzero(fold_ids != f), np.flatnonzero(fold_ids == f))
                  for f in np.unique(fold_ids)]
    else:
        outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(outer.split(x, y, groups))
    proba = np.full((len(y), len(classes)), np.nan)
    prior = np.full((len(y), len(classes)), np.nan)
    best: list[dict] = []
    for train, test in splits:
        inner = StratifiedGroupKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
        search = GridSearchCV(clone(pipeline), grid, scoring="balanced_accuracy", cv=inner,
                              n_jobs=n_jobs, refit=True, error_score="raise")
        search.fit(x[train], y[train], groups=groups[train])
        fold_proba = search.predict_proba(x[test])
        proba[np.ix_(test, search.classes_)] = fold_proba
        proba[test] = np.nan_to_num(proba[test], nan=0.0)
        # Prior implicite : probabilités hors pli internes du modèle retenu (apprentissage seul).
        oof = cross_val_predict(clone(search.best_estimator_), x[train], y[train],
                                groups=groups[train], cv=inner, method="predict_proba",
                                n_jobs=n_jobs)
        fold_prior = np.zeros(len(classes))
        fold_prior[np.unique(y[train])] = oof.mean(axis=0)
        prior[test] = fold_prior
        best.append(search.best_params_)
    cases, case_true, case_proba = aggregate_cases(case_ids, y, proba)
    return CVResult(model=model, classes=classes, image_proba=proba, case_ids=cases,
                    case_true=case_true, case_proba=case_proba, best_params=best,
                    image_prior=prior)


def fixed_cross_validation(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, case_ids: Sequence[str],
    estimator: Pipeline, n_classes: int, n_splits: int = 5, seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Validation croisée groupée à hyperparamètres fixés (test de permutation)."""
    outer = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    proba = np.zeros((len(y), n_classes))
    for train, test in outer.split(x, y, groups):
        fitted = clone(estimator).fit(x[train], y[train])
        proba[np.ix_(test, fitted.classes_)] = fitted.predict_proba(x[test])
    _, case_true, case_proba = aggregate_cases(case_ids, y, proba)
    return case_true, case_proba


# ---------------------------------------------------------------------------
# Métriques
# ---------------------------------------------------------------------------
def classification_metrics(y_true: np.ndarray, proba: np.ndarray, classes: list[str]) -> dict:
    """Exactitude équilibrée, F1 macro, rappels par classe, AUC, matrice de confusion."""
    labels = list(range(len(classes)))
    y_pred = proba.argmax(axis=1)
    out: dict = {
        "n": int(len(y_true)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0)),
        "recall_per_class": {
            classes[i]: float(r) for i, r in enumerate(
                recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0))
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    out["roc_auc"] = roc_auc(y_true, proba)
    return out


def roc_auc(y_true: np.ndarray, proba: np.ndarray) -> float | None:
    """AUC (binaire) ou AUC macro un-contre-tous (multiclasse) ; ``None`` si non défini."""
    present = np.unique(y_true)
    if present.size < 2:
        return None
    if proba.shape[1] == 2:
        return float(roc_auc_score(y_true, proba[:, 1]))
    if present.size < proba.shape[1]:
        return None
    return float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))


def bootstrap_ci(
    y_true: np.ndarray,
    proba: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float | None],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Intervalle de confiance percentile par rééchantillonnage des cas."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        value = metric(y_true[idx], proba[idx])
        if value is not None and np.isfinite(value):
            values.append(value)
    if not values:
        return (float("nan"), float("nan"))
    low, high = np.percentile(values, (100 * alpha / 2, 100 * (1 - alpha / 2)))
    return float(low), float(high)


def balanced_accuracy_from_proba(y_true: np.ndarray, proba: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true, proba.argmax(axis=1)))


def paired_bootstrap_difference(
    y_true: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float | None],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Différence appariée metric(A) − metric(B) sur les **mêmes** cas rééchantillonnés.

    Renvoie la différence observée, son IC à 95 % (percentiles) et une valeur p
    bilatérale approchée (part des rééchantillons de signe opposé, × 2, bornée à 1).
    """
    observed_a, observed_b = metric(y_true, proba_a), metric(y_true, proba_b)
    observed = None if observed_a is None or observed_b is None else observed_a - observed_b
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        a, b = metric(y_true[idx], proba_a[idx]), metric(y_true[idx], proba_b[idx])
        if a is not None and b is not None:
            diffs.append(a - b)
    if observed is None or not diffs:
        return {"difference": observed, "ci95": (float("nan"), float("nan")), "p_value": None}
    arr = np.array(diffs)
    low, high = np.percentile(arr, (2.5, 97.5))
    opposite = (arr <= 0).mean() if observed > 0 else (arr >= 0).mean()
    return {"difference": float(observed), "ci95": (float(low), float(high)),
            "p_value": float(min(1.0, 2 * opposite))}


def bootstrap_indices(n: int, n_boot: int = 2000, seed: int = 0) -> np.ndarray:
    """Indices de rééchantillonnage des cas, shape ``(n_boot, n)``.

    Tirés exactement comme dans ``bootstrap_ci`` (même générateur, même ordre d'appels) :
    pour un modèle unique, les intervalles obtenus sont identiques. Partager ces indices
    entre toutes les méthodes rend chaque comparaison appariée.
    """
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, n, size=n) for _ in range(n_boot)])


def bootstrap_metric_runs(
    y_true: np.ndarray,
    runs: Sequence[np.ndarray],
    metric: Callable[[np.ndarray, np.ndarray], float | None],
    indices: np.ndarray,
) -> np.ndarray:
    """Métrique de chaque rééchantillon, **moyennée sur les répétitions** (graines).

    ``runs`` : probabilités au niveau du cas de chaque répétition (mêmes cas, même ordre).
    Renvoie un tableau ``(n_boot,)`` ; NaN là où le métrique n'est pas défini.
    """
    values = np.full((len(runs), len(indices)), np.nan)
    for k, proba in enumerate(runs):
        for b, idx in enumerate(indices):
            value = metric(y_true[idx], proba[idx])
            if value is not None:
                values[k, b] = value
    return values.mean(axis=0)


def paired_difference_from_bootstrap(observed_a: float, observed_b: float,
                                     boot_a: np.ndarray, boot_b: np.ndarray) -> dict:
    """Différence appariée A − B à partir de rééchantillons communs (mêmes indices).

    Même définition que ``paired_bootstrap_difference`` (IC percentile, p bilatérale).
    """
    observed = float(observed_a - observed_b)
    diffs = boot_a - boot_b
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return {"difference": observed, "ci95": (float("nan"), float("nan")), "p_value": None}
    low, high = np.percentile(diffs, (2.5, 97.5))
    opposite = (diffs <= 0).mean() if observed > 0 else (diffs >= 0).mean()
    return {"difference": observed, "ci95": (float(low), float(high)),
            "p_value": float(min(1.0, 2 * opposite))}


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Valeurs p ajustées par la procédure de Holm (famille de comparaisons)."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


def permutation_test(
    x: np.ndarray, y: np.ndarray, groups: np.ndarray, case_ids: Sequence[str],
    estimator: Pipeline, n_classes: int, observed: float, n_permutations: int = 200,
    seed: int = 0, n_jobs: int = 1,
) -> dict:
    """Test de permutation : étiquettes permutées **au niveau des cas** (hyperparamètres fixés).

    p = (1 + #{score permuté ≥ score observé}) / (1 + n_permutations).
    """
    rng = np.random.default_rng(seed)
    case_label: dict[str, int] = {}
    for case, label in zip(case_ids, y, strict=True):
        case_label.setdefault(case, int(label))
    case_list = list(case_label)
    permuted = []
    for _ in range(n_permutations):
        shuffled = rng.permutation([case_label[c] for c in case_list])
        mapping = dict(zip(case_list, shuffled, strict=True))
        permuted.append(np.array([mapping[c] for c in case_ids]))

    def score(y_perm: np.ndarray) -> float:
        t, p = fixed_cross_validation(x, y_perm, groups, case_ids, estimator, n_classes,
                                      seed=seed)
        return balanced_accuracy_from_proba(t, p)

    scores_arr = np.array(Parallel(n_jobs=n_jobs)(delayed(score)(yp) for yp in permuted))
    return {
        "n_permutations": n_permutations,
        "observed": observed,
        "null_mean": float(scores_arr.mean()),
        "null_p95": float(np.percentile(scores_arr, 95)),
        "p_value": float((1 + (scores_arr >= observed).sum()) / (1 + n_permutations)),
    }

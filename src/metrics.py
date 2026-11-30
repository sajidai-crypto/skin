"""Métriques d'évaluation de la segmentation et du pourcentage — document 06 §8.1.

Conventions pour les masques vides (documentées et testées) :

- les deux masques vides → Dice = IoU = 1 ;
- un seul masque vide → Dice = IoU = 0 ;
- précision ou rappel non définis → ``None`` (affiché « NA »), jamais 0 implicite.

Pour des masques binaires, le F1 pixel à pixel est **identique** au Dice ; les
deux sont rapportés car le cahier des charges les demande.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentationScores:
    tp: int
    fp: int
    fn: int
    tn: int
    dice: float
    iou: float
    precision: float | None
    recall: float | None

    @property
    def f1(self) -> float:
        """F1 pixel à pixel (= Dice pour des masques binaires)."""
        return self.dice


def _check_pair(pred: np.ndarray, ref: np.ndarray) -> None:
    if pred.shape != ref.shape:
        raise ValueError(f"Dimensions différentes : {pred.shape} et {ref.shape}.")


def segmentation_scores(
    pred: np.ndarray, ref: np.ndarray, within: np.ndarray | None = None
) -> SegmentationScores:
    """Matrice de confusion pixel à pixel et métriques dérivées.

    ``within`` restreint l'évaluation à un domaine (p. ex. le membre de référence
    pour évaluer la zone).
    """
    _check_pair(pred, ref)
    p = pred.astype(bool)
    r = ref.astype(bool)
    if within is not None:
        _check_pair(pred, within)
        domain = within.astype(bool)
        p, r = p & domain, r & domain
        total = int(domain.sum())
    else:
        total = p.size
    tp = int((p & r).sum())
    fp = int((p & ~r).sum())
    fn = int((~p & r).sum())
    tn = total - tp - fp - fn
    denom = 2 * tp + fp + fn
    dice = 1.0 if denom == 0 else 2 * tp / denom
    union = tp + fp + fn
    iou = 1.0 if union == 0 else tp / union
    precision = None if tp + fp == 0 else tp / (tp + fp)
    recall = None if tp + fn == 0 else tp / (tp + fn)
    return SegmentationScores(tp=tp, fp=fp, fn=fn, tn=tn, dice=dice, iou=iou,
                              precision=precision, recall=recall)


def dice(pred: np.ndarray, ref: np.ndarray) -> float:
    return segmentation_scores(pred, ref).dice


def iou(pred: np.ndarray, ref: np.ndarray) -> float:
    return segmentation_scores(pred, ref).iou


def area_error(percent_auto: float, percent_ref: float) -> tuple[float, float | None]:
    """Erreur absolue signée (points de %) et erreur relative (``None`` si P_ref = 0)."""
    absolute = percent_auto - percent_ref
    relative = None if percent_ref == 0 else absolute / percent_ref
    return absolute, relative


@dataclass(frozen=True)
class BlandAltman:
    n: int
    bias: float
    sd: float
    loa_low: float
    loa_high: float


def bland_altman(auto: Sequence[float], ref: Sequence[float]) -> BlandAltman:
    """Accord entre deux mesures : biais moyen et limites d'accord ± 1,96 σ."""
    a = np.asarray(auto, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("Deux séries de même longueur sont attendues.")
    if a.size < 2:
        raise ValueError("Au moins deux paires de mesures sont nécessaires.")
    diff = a - b
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1))
    return BlandAltman(n=int(a.size), bias=bias, sd=sd, loa_low=bias - 1.96 * sd,
                       loa_high=bias + 1.96 * sd)

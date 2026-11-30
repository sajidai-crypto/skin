"""Métriques : conventions des masques vides, valeurs connues, Bland–Altman."""

from __future__ import annotations

import numpy as np
import pytest

from src.metrics import area_error, bland_altman, dice, iou, segmentation_scores


def test_empty_mask_conventions():
    empty = np.zeros((10, 10), dtype=bool)
    full = np.ones((10, 10), dtype=bool)
    both = segmentation_scores(empty, empty)
    assert both.dice == 1.0 and both.iou == 1.0
    assert both.precision is None and both.recall is None
    one = segmentation_scores(empty, full)
    assert one.dice == 0.0 and one.iou == 0.0
    assert one.precision is None and one.recall == 0.0


def test_known_values():
    pred = np.zeros((10, 10), dtype=bool)
    ref = np.zeros((10, 10), dtype=bool)
    pred[0:4, 0:5] = True      # 20 px
    ref[2:6, 0:5] = True       # 20 px, recouvrement 10 px
    s = segmentation_scores(pred, ref)
    assert (s.tp, s.fp, s.fn, s.tn) == (10, 10, 10, 70)
    assert s.dice == pytest.approx(0.5) and s.f1 == s.dice
    assert s.iou == pytest.approx(1 / 3)
    assert s.precision == pytest.approx(0.5) and s.recall == pytest.approx(0.5)
    assert iou(pred, ref) == pytest.approx(dice(pred, ref) / (2 - dice(pred, ref)))


def test_within_domain():
    pred = np.ones((10, 10), dtype=bool)
    ref = np.zeros((10, 10), dtype=bool)
    ref[0:5, :] = True
    domain = np.zeros((10, 10), dtype=bool)
    domain[0:5, :] = True
    assert segmentation_scores(pred, ref, within=domain).dice == 1.0


def test_shape_mismatch():
    with pytest.raises(ValueError):
        segmentation_scores(np.zeros((3, 3)), np.zeros((4, 4)))


def test_area_error():
    assert area_error(12.0, 10.0) == (pytest.approx(2.0), pytest.approx(0.2))
    assert area_error(1.0, 0.0) == (1.0, None)


def test_bland_altman():
    ba = bland_altman([11.0, 12.0, 13.0], [10.0, 10.0, 10.0])
    assert ba.n == 3 and ba.bias == pytest.approx(2.0)
    assert ba.sd == pytest.approx(1.0)
    assert ba.loa_low == pytest.approx(2.0 - 1.96) and ba.loa_high == pytest.approx(2.0 + 1.96)
    with pytest.raises(ValueError):
        bland_altman([1.0], [1.0])
    with pytest.raises(ValueError):
        bland_altman([1.0, 2.0], [1.0])

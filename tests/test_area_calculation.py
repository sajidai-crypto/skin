"""Calcul de surface : valeurs exactes, zones d'exclusion (EF-63), erreurs bloquantes."""

from __future__ import annotations

import numpy as np
import pytest

from src.area_calculation import compute_area
from src.exceptions import CalculationError, MaskConsistencyError


def _masks():
    body = np.zeros((120, 120), dtype=bool)
    body[10:110, 10:110] = True                 # 10 000 px
    lesion = np.zeros_like(body)
    lesion[50:60, 50:60] = True                 # carré 10 × 10 intérieur
    return body, lesion


def test_exact_percent_and_interval():
    body, lesion = _masks()
    area = compute_area(body, lesion)
    assert area.body_px == 10_000 and area.lesion_px == 100
    assert area.percent == pytest.approx(1.0)
    # Érosion d'un pixel (croix) : 8 × 8 ; dilatation : 10 × 10 + 4 × 10.
    assert area.percent_low == pytest.approx(0.64)
    assert area.percent_high == pytest.approx(1.40)
    assert area.n_components == 1 and area.max_component_px == 100
    assert area.removed_outside_px == 0 and area.excluded_px == 0


def test_lesion_outside_body_is_removed_and_counted():
    body, lesion = _masks()
    lesion[0:5, 0:5] = True                     # 25 px hors du membre
    area = compute_area(body, lesion)
    assert area.removed_outside_px == 25
    assert area.lesion_px == 100


def test_exclusion_zone():
    body = np.ones((100, 100), dtype=bool)
    lesion = np.zeros_like(body)
    lesion[0:10, 0:20] = True                   # 200 px
    exclusion = np.zeros_like(body)
    exclusion[:, 0:10] = True                   # 1 000 px, dont 100 de zone
    area = compute_area(body, lesion, exclusion)
    assert area.body_px == 9_000 and area.lesion_px == 100
    assert area.percent == pytest.approx(100 * 100 / 9_000)
    assert area.excluded_px == 1_000 and area.excluded_fraction == pytest.approx(0.1)


def test_empty_exclusion_changes_nothing():
    body, lesion = _masks()
    assert compute_area(body, lesion, np.zeros_like(body)) == compute_area(body, lesion)


def test_uint8_masks_accepted():
    body, lesion = _masks()
    area = compute_area(body.astype(np.uint8) * 255, lesion.astype(np.uint8))
    assert area.percent == pytest.approx(1.0)


def test_empty_lesion_and_full_lesion():
    body, _ = _masks()
    assert compute_area(body, np.zeros_like(body)).percent == 0.0
    full = compute_area(body, body.copy())
    assert full.percent == pytest.approx(100.0) and full.percent_high == pytest.approx(100.0)


def test_interval_brackets_percent():
    rng = np.random.default_rng(0)
    body = np.ones((80, 80), dtype=bool)
    lesion = rng.random((80, 80)) > 0.7
    area = compute_area(body, lesion)
    assert area.percent_low <= area.percent <= area.percent_high


def test_blocking_errors():
    body, lesion = _masks()
    with pytest.raises(CalculationError):
        compute_area(np.zeros_like(body), lesion)
    with pytest.raises(CalculationError):
        compute_area(body, lesion, exclusion_mask=np.ones_like(body))
    with pytest.raises(MaskConsistencyError):
        compute_area(body, lesion[:, :100])
    with pytest.raises(MaskConsistencyError):
        compute_area(body, lesion.astype(np.uint8) * 3)

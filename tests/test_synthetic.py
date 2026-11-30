"""Générateur synthétique : reproductibilité et exactitude de la vérité terrain."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from src.color_spaces import rgb_to_lab
from src.synthetic import SKIN_TONE_PRESETS, SyntheticParams, generate_case


def test_reproducible():
    a = generate_case(SyntheticParams(seed=5))
    b = generate_case(SyntheticParams(seed=5))
    c = generate_case(SyntheticParams(seed=6))
    assert np.array_equal(a.rgb, b.rgb) and np.array_equal(a.lesion_mask, b.lesion_mask)
    assert not np.array_equal(a.rgb, c.rgb)


def test_ground_truth_is_exact(light_case):
    assert light_case.rgb.dtype == np.uint8 and light_case.rgb.shape == (480, 640, 3)
    assert not (light_case.lesion_mask & ~light_case.body_mask).any()
    expected = 100.0 * light_case.lesion_mask.sum() / light_case.body_mask.sum()
    assert light_case.true_percent == pytest.approx(expected)
    assert 0.0 < light_case.true_percent < 50.0


def test_no_plaque_case(no_lesion_case):
    assert no_lesion_case.true_percent == 0.0 and not no_lesion_case.lesion_mask.any()


def test_skin_tone_presets_order():
    means = []
    for name in ("clair", "intermediaire", "fonce"):
        case = generate_case(SyntheticParams(skin_lab=SKIN_TONE_PRESETS[name], n_plaques=0))
        means.append(float(rgb_to_lab(case.rgb)[..., 0][case.body_mask].mean()))
    assert means[0] > means[1] > means[2]


def test_plaques_are_redder(light_case):
    lab = rgb_to_lab(light_case.rgb)
    healthy = light_case.body_mask & ~light_case.lesion_mask
    assert lab[..., 1][light_case.lesion_mask].mean() > lab[..., 1][healthy].mean() + 5.0


def test_jpeg_option():
    case = generate_case(SyntheticParams(jpeg_quality=60))
    assert case.rgb.dtype == np.uint8 and case.rgb.shape == (480, 640, 3)


def test_invalid_radius():
    with pytest.raises(ValidationError):
        SyntheticParams(plaque_radius_px=(30, 10))

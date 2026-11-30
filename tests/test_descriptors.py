"""Descripteurs traditionnels : cohérence, robustesse aux régions vides, sens physique."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from src.color_spaces import rgb_to_hsv, rgb_to_lab
from src.descriptors import (
    FAMILIES,
    extract_descriptors,
    feature_family,
    glcm_features,
    lbp_features,
)
from src.lesion_segmentation import segment_lesion
from src.models import DescriptorParams


def _descriptors(case, lesion_mask=None):
    lesion = segment_lesion(case.rgb, case.body_mask)
    lab, hsv = rgb_to_lab(case.rgb), rgb_to_hsv(case.rgb)
    mask = lesion.mask if lesion_mask is None else lesion_mask
    return extract_descriptors(lab, hsv, case.body_mask, mask, lesion.reference)


def test_vector_is_stable_and_complete(light_case, dark_case):
    a = _descriptors(light_case)
    b = _descriptors(dark_case)
    assert list(a) == list(b)                       # même ordre, mêmes noms
    assert a["lesion_detected"] == 1.0
    assert all(math.isfinite(v) for v in a.values())
    assert {feature_family(n) for n in a} == set(FAMILIES) | {"indicator"}


def test_relative_features_measure_redness(light_case):
    d = _descriptors(light_case)
    assert d["lesion_relative_z_a"] > 3.0           # plaques nettement plus rouges que la peau
    assert d["lesion_relative_delta_e"] > 5.0
    assert d["lesion_shape_fraction"] == pytest.approx(light_case.true_percent / 100, abs=0.02)


def test_no_lesion_gives_nan_and_indicator(no_lesion_case):
    empty = np.zeros_like(no_lesion_case.body_mask)
    d = _descriptors(no_lesion_case, lesion_mask=empty)
    assert d["lesion_detected"] == 0.0
    assert math.isnan(d["lesion_relative_z_a"]) and math.isnan(d["lesion_glcm_d1_contrast"])
    assert math.isfinite(d["skin_glcm_d1_contrast"]) and math.isfinite(d["skin_color_L_mean"])


def test_lbp_histograms_sum_to_one(light_case):
    gray = (rgb_to_lab(light_case.rgb)[..., 0] * 2.55).astype(np.uint8)
    out = lbp_features(gray, light_case.body_mask, DescriptorParams(), "skin")
    for radius in DescriptorParams().lbp_radii:
        total = sum(v for k, v in out.items() if k.startswith(f"skin_lbp_r{radius}_"))
        assert total == pytest.approx(1.0)


def test_glcm_ignores_pixels_outside_region():
    rng = np.random.default_rng(0)
    gray = np.full((100, 100), 120, dtype=np.uint8)
    gray[:, 50:] = rng.integers(0, 256, size=(100, 50), dtype=np.uint8)   # bruit hors région
    mask = np.zeros((100, 100), dtype=bool)
    mask[:, :48] = True                                                     # région uniforme
    out = glcm_features(gray, mask, DescriptorParams(), "r")
    assert out["r_glcm_d1_contrast"] == pytest.approx(0.0)
    assert out["r_glcm_d1_energy"] == pytest.approx(1.0)


def test_texture_distinguishes_smooth_and_rough():
    rng = np.random.default_rng(1)
    smooth = np.full((80, 80), 100, dtype=np.uint8) + rng.integers(0, 3, (80, 80), dtype=np.uint8)
    rough = rng.integers(0, 256, size=(80, 80), dtype=np.uint8)
    mask = np.ones((80, 80), dtype=bool)
    params = DescriptorParams()
    assert (glcm_features(rough, mask, params, "x")["x_glcm_d1_contrast"]
            > 10 * glcm_features(smooth, mask, params, "x")["x_glcm_d1_contrast"])


def test_params_validation():
    with pytest.raises(ValidationError):
        DescriptorParams(lbp_radii=(0,))
    with pytest.raises(ValidationError):
        DescriptorParams(gabor_wavelengths_px=(1.0,))

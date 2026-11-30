"""Prétraitement : redimensionnement sans agrandissement, débruitage, options de couleur."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from src.image_preprocessing import apply_gamma, gray_world, preprocess, resize_to_max_side
from src.models import DenoiseMethod, PreprocessingParams
from tests.conftest import noisy_rgb


def test_no_upscaling():
    rgb = noisy_rgb(200, 300)
    out, scale = resize_to_max_side(rgb, 1024)
    assert out.shape == rgb.shape and scale == 1.0


def test_downscaling_keeps_aspect():
    rgb = noisy_rgb(1024, 2048)
    out, scale = resize_to_max_side(rgb, 1024)
    assert out.shape == (512, 1024, 3) and scale == pytest.approx(0.5)


def test_default_preprocessing_keeps_colors_flag_off():
    pre = preprocess(noisy_rgb(200, 300))
    assert not pre.color_modified
    assert pre.rgb.shape == (200, 300, 3) and pre.scale == 1.0
    assert any("médian" in op for op in pre.operations)


@pytest.mark.parametrize("method", list(DenoiseMethod))
def test_denoise_methods_preserve_shape(method):
    pre = preprocess(noisy_rgb(), PreprocessingParams(denoise_method=method))
    assert pre.rgb.shape == (200, 240, 3) and pre.rgb.dtype == np.uint8


def test_no_denoise_is_identity():
    rgb = noisy_rgb()
    pre = preprocess(rgb, PreprocessingParams(denoise_method=DenoiseMethod.NONE))
    assert np.array_equal(pre.rgb, rgb) and pre.operations == ()


def test_color_options_are_flagged():
    params = PreprocessingParams(clahe_enabled=True, gray_world_enabled=True, gamma=1.5)
    pre = preprocess(noisy_rgb(), params)
    assert pre.color_modified
    assert sum("modifie les couleurs" in op for op in pre.operations) == 3


def test_gamma():
    gray = np.full((4, 4, 3), 64, dtype=np.uint8)
    assert np.array_equal(apply_gamma(gray, 1.0), gray)
    assert apply_gamma(gray, 2.0).mean() > gray.mean()


def test_gray_world_balances_channels():
    rng = np.random.default_rng(0)
    rgb = np.clip(rng.normal([150, 100, 80], 10, size=(64, 64, 3)), 0, 255).astype(np.uint8)
    means = gray_world(rgb).reshape(-1, 3).mean(axis=0)
    assert means.max() - means.min() < 2.0


def test_median_kernel_must_be_odd():
    with pytest.raises(ValidationError):
        PreprocessingParams(median_ksize=4)

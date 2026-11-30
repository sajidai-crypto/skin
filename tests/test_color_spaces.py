"""Conversions colorimétriques : unités physiques et plages circulaires."""

from __future__ import annotations

import numpy as np
import pytest

from src.color_spaces import (
    chroma,
    delta_e76,
    ensure_rgb_uint8,
    hue_in_range,
    ita_degrees,
    lab_to_rgb,
    rgb_to_hsv,
    rgb_to_lab,
    rgb_to_ycrcb,
)


def _pixel(r: int, g: int, b: int) -> np.ndarray:
    return np.array([[[r, g, b]]], dtype=np.uint8)


def test_lab_units_are_cie():
    white = rgb_to_lab(_pixel(255, 255, 255))[0, 0]
    black = rgb_to_lab(_pixel(0, 0, 0))[0, 0]
    assert white[0] == pytest.approx(100.0, abs=0.1)
    assert abs(white[1]) < 0.5 and abs(white[2]) < 0.5
    assert black[0] == pytest.approx(0.0, abs=0.1)


def test_lab_red_has_positive_a():
    red = rgb_to_lab(_pixel(200, 30, 30))[0, 0]
    assert red[1] > 40.0


def test_lab_roundtrip():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    back = lab_to_rgb(rgb_to_lab(rgb))
    assert np.abs(back.astype(int) - rgb.astype(int)).max() <= 1


def test_hsv_hue_in_degrees():
    hsv_red = rgb_to_hsv(_pixel(255, 0, 0))[0, 0]
    hsv_green = rgb_to_hsv(_pixel(0, 255, 0))[0, 0]
    hsv_blue = rgb_to_hsv(_pixel(0, 0, 255))[0, 0]
    assert hsv_red[0] == pytest.approx(0.0, abs=0.5)
    assert hsv_green[0] == pytest.approx(120.0, abs=0.5)
    assert hsv_blue[0] == pytest.approx(240.0, abs=0.5)
    assert hsv_red[1] == pytest.approx(1.0) and hsv_red[2] == pytest.approx(1.0)


def test_hue_is_below_360():
    rng = np.random.default_rng(1)
    rgb = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    hue = rgb_to_hsv(rgb)[..., 0]
    assert hue.min() >= 0.0 and hue.max() < 360.0


def test_circular_hue_range():
    hue = np.array([0.0, 10.0, 20.0, 25.0, 180.0, 329.0, 330.0, 359.0])
    inside = hue_in_range(hue, 330.0, 20.0)
    assert inside.tolist() == [True, True, True, False, False, False, True, True]
    assert hue_in_range(hue, 10.0, 25.0).tolist() == [
        False, True, True, True, False, False, False, False]


def test_ycrcb_skin_tone_in_chai_ngan_range():
    ycrcb = rgb_to_ycrcb(_pixel(190, 150, 130))[0, 0]
    assert 133 <= ycrcb[1] <= 173 and 77 <= ycrcb[2] <= 127


def test_chroma_and_delta_e():
    lab = np.array([[[50.0, 3.0, 4.0]]], dtype=np.float32)
    assert chroma(lab)[0, 0] == pytest.approx(5.0)
    assert delta_e76(lab, np.array([50.0, 0.0, 0.0]))[0, 0] == pytest.approx(5.0)


def test_ita():
    assert ita_degrees(50.0, 10.0) == pytest.approx(0.0)
    assert ita_degrees(60.0, 10.0) == pytest.approx(45.0)
    assert ita_degrees(40.0, 10.0) == pytest.approx(-45.0)


@pytest.mark.parametrize(
    "bad",
    [np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 4, 3), dtype=np.float32),
     np.zeros((4, 4, 4), dtype=np.uint8)],
)
def test_ensure_rgb_uint8_rejects(bad):
    with pytest.raises(ValueError):
        ensure_rgb_uint8(bad)

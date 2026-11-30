"""Segmentation du membre (M1, M2, M3) sur images synthétiques à vérité terrain exacte.

Ces tests vérifient l'implémentation dans des conditions contrôlées (fond uni,
membre net) ; ils ne mesurent pas la performance sur des images cliniques.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.body_segmentation import background_model, border_band, segment_body, skin_mask_ycrcb
from src.metrics import segmentation_scores
from src.models import BodyMethod, BodySegmentationParams, QualityStatus
from src.synthetic import SyntheticParams, generate_case


@pytest.mark.parametrize("method", list(BodyMethod))
def test_methods_recover_synthetic_limb(light_case, method):
    result = segment_body(light_case.rgb, BodySegmentationParams(method=method))
    assert segmentation_scores(result.mask, light_case.body_mask).iou >= 0.98
    assert result.status == QualityStatus.VALIDE


@pytest.mark.parametrize("method", list(BodyMethod))
def test_dark_skin_limb(dark_case, method):
    result = segment_body(dark_case.rgb, BodySegmentationParams(method=method))
    assert segmentation_scores(result.mask, dark_case.body_mask).iou >= 0.98


def test_masks_are_bool_and_hole_free(light_case):
    rgb = light_case.rgb.copy()
    # Grande plaque blanche (squames) que la règle de peau M1 exclut.
    cv2.circle(rgb, (320, 240), 40, (245, 245, 245), -1)
    result = segment_body(rgb, BodySegmentationParams(method=BodyMethod.M1_SKIN_YCRCB))
    assert not result.m1[240, 320]           # exclue par M1…
    assert result.mask[240, 320]             # … mais réintégrée par le remplissage des trous
    assert result.mask.dtype == bool and result.mask.shape == rgb.shape[:2]


def test_deterministic(light_case):
    first = segment_body(light_case.rgb)
    second = segment_body(light_case.rgb)
    assert np.array_equal(first.mask, second.mask)


def test_roi_restricts_mask(light_case):
    roi = (0, 0, 320, 480)
    for method in BodyMethod:
        result = segment_body(light_case.rgb, BodySegmentationParams(method=method, roi=roi))
        assert not result.mask[:, 330:].any()


def test_full_frame_skin_does_not_crash():
    case = generate_case(SyntheticParams(limb_radius_ratio=0.45, seed=7))
    crop = np.ascontiguousarray(case.rgb[200:330, 150:500])   # uniquement de la peau
    result = segment_body(crop)
    assert result.mask.mean() > 0.9


def test_no_skin_is_invalid():
    rng = np.random.default_rng(0)
    blue = np.zeros((200, 300, 3), dtype=np.uint8)
    blue[..., 2] = rng.integers(150, 255, size=(200, 300), dtype=np.uint8)
    result = segment_body(blue, BodySegmentationParams(method=BodyMethod.M1_SKIN_YCRCB))
    assert not result.mask.any()
    assert result.status == QualityStatus.INVALIDE
    assert "MEMBRE_VIDE" in {issue.code for issue in result.issues}


def test_background_threshold_floor(light_case):
    from src.color_spaces import rgb_to_lab

    params = BodySegmentationParams()
    _, distance, threshold = background_model(rgb_to_lab(light_case.rgb), params)
    assert threshold >= params.delta_e_min
    assert distance.dtype == np.float32


def test_border_band_width():
    band = border_band((100, 200), 0.05)
    assert band[:5, :].all() and band[:, :5].all()
    assert not band[5:95, 5:195].any()


def test_skin_rule_on_known_colors():
    rgb = np.array([[[190, 150, 130], [40, 60, 200]]], dtype=np.uint8)
    mask = skin_mask_ycrcb(rgb, BodySegmentationParams())
    assert mask.tolist() == [[True, False]]

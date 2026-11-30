"""Segmentation de la zone candidate (A, B, C, D) sur images synthétiques.

Le masque de vérité terrain du membre est fourni pour isoler l'étape « zone ».
"""

from __future__ import annotations

import numpy as np
import pytest

from src.exceptions import LesionSegmentationError
from src.lesion_segmentation import (
    build_color_context,
    otsu_with_separability,
    segment_lesion,
)
from src.metrics import segmentation_scores
from src.models import (
    LabMode,
    LabParams,
    LesionMethod,
    LesionSegmentationParams,
)

ADAPTIVE_METHODS = [LesionMethod.B_LAB, LesionMethod.C_COMBINED, LesionMethod.D_KMEANS]


def _run(case, method, **kwargs):
    params = LesionSegmentationParams(method=method, **kwargs)
    return segment_lesion(case.rgb, case.body_mask, params)


@pytest.mark.parametrize("method", ADAPTIVE_METHODS)
@pytest.mark.parametrize("case_name", ["light_case", "dark_case"])
def test_adaptive_methods_on_clean_cases(request, case_name, method):
    case = request.getfixturevalue(case_name)
    result = _run(case, method)
    scores = segmentation_scores(result.mask, case.lesion_mask, within=case.body_mask)
    assert scores.dice >= 0.9


@pytest.mark.parametrize("method", ADAPTIVE_METHODS)
def test_no_lesion_guard(no_lesion_case, method):
    """Garde-fou : sur une peau sans plaque, les méthodes relatives ne « trouvent » rien."""
    result = _run(no_lesion_case, method)
    assert not result.mask.any()


@pytest.mark.parametrize("method", list(LesionMethod))
def test_mask_inside_body(light_case, method):
    result = _run(light_case, method)
    assert result.mask.dtype == bool
    assert not (result.mask & ~light_case.body_mask).any()
    assert not (result.raw_mask & ~light_case.body_mask).any()


def test_method_c_outputs(light_case):
    result = _run(light_case, LesionMethod.C_COMBINED)
    assert set(result.maps) == {"érythème", "squames", "texture"}
    assert result.threshold >= LesionSegmentationParams().combined.tau_min
    assert 0.0 <= result.separability <= 1.0
    assert result.score_map.shape == light_case.body_mask.shape


def test_method_d_clusters(light_case):
    result = _run(light_case, LesionMethod.D_KMEANS)
    assert 1 <= len(result.clusters) <= 3
    assert any(c.is_candidate for c in result.clusters)
    assert sum(c.n_pixels for c in result.clusters) <= int(light_case.body_mask.sum())


def test_method_b_absolute_mode(light_case):
    result = _run(light_case, LesionMethod.B_LAB, lab=LabParams(mode=LabMode.ABSOLUTE))
    assert result.score_label == "a*"
    assert not (result.mask & ~light_case.body_mask).any()


def test_specular_spot_not_detected(perturbed_case):
    result = _run(perturbed_case, LesionMethod.C_COMBINED)
    spot = result.specular & ~perturbed_case.lesion_mask
    assert spot.any()
    assert not (result.mask & spot).any()


def test_reference_reuse_gives_same_result(light_case):
    params = LesionSegmentationParams()
    ctx = build_color_context(light_case.rgb, light_case.body_mask, params)
    a = segment_lesion(light_case.rgb, light_case.body_mask, params, context=ctx)
    b = segment_lesion(light_case.rgb, light_case.body_mask, params)
    assert np.array_equal(a.mask, b.mask)


def test_reference_statistics_are_skin(light_case):
    result = _run(light_case, LesionMethod.C_COMBINED)
    skin_l, skin_a, _ = light_case.params.skin_lab
    assert result.reference.l_star.median == pytest.approx(skin_l, abs=2.0)
    assert result.reference.a_star.median == pytest.approx(skin_a, abs=2.0)
    assert not (result.reference.domain & light_case.lesion_mask).any()


def test_errors():
    rgb = np.zeros((50, 60, 3), dtype=np.uint8)
    with pytest.raises(LesionSegmentationError):
        segment_lesion(rgb, np.zeros((50, 60), dtype=bool))
    with pytest.raises(LesionSegmentationError):
        segment_lesion(rgb, np.ones((40, 60), dtype=bool))


def test_otsu_separability():
    two_modes = np.concatenate([np.zeros(500), np.full(500, 10.0)])
    threshold, eta = otsu_with_separability(two_modes)
    assert 0.0 <= threshold < 10.0 and eta == pytest.approx(1.0)
    assert otsu_with_separability(np.full(100, 3.0)) == (3.0, 0.0)

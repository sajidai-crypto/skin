"""Intégration : pipeline complet, règle de présentation, traçabilité et confidentialité."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from src.models import (
    AnalysisParams,
    AnalysisResult,
    BodyMethod,
    BodySegmentationParams,
    PreprocessingParams,
    QualityStatus,
)
from src.pipeline import analyze_bytes, run_analysis
from src.synthetic import SyntheticParams, generate_case
from src.utilities import params_hash
from tests.conftest import encode


def test_end_to_end_clean_case(light_case):
    output = run_analysis(light_case.rgb)
    result = output.result
    assert result.status == QualityStatus.VALIDE
    assert result.reported_percent is not None
    assert abs(result.reported_percent - light_case.true_percent) <= 1.0
    low, high = result.reported_interval
    assert low <= result.reported_percent <= high
    assert set(result.timings_ms) == {"pretraitement", "membre", "zone", "surface"}


def test_result_json_roundtrip_without_identifying_data(light_case):
    result = run_analysis(light_case.rgb).result
    payload = result.model_dump_json()
    assert AnalysisResult.model_validate_json(payload) == result
    data = json.loads(payload)
    assert len(data["analysis_id"]) == 12
    assert not {"filename", "path", "exif", "name"} & set(data)
    assert data["disclaimer"] and data["library_versions"]["numpy"]


def test_invalid_status_hides_percent(light_case):
    exclusion = np.ones(light_case.body_mask.shape, dtype=bool)   # tout le membre exclu
    result = run_analysis(light_case.rgb, exclusion_mask=exclusion).result
    assert result.status == QualityStatus.INVALIDE
    assert result.reported_percent is None and result.area is None
    assert "SURFACE_INDEFINIE" in {issue.code for issue in result.issues}


def test_no_skin_is_invalid():
    rng = np.random.default_rng(0)
    blue = np.zeros((240, 320, 3), dtype=np.uint8)
    blue[..., 2] = rng.integers(150, 255, size=(240, 320), dtype=np.uint8)
    params = AnalysisParams(body=BodySegmentationParams(method=BodyMethod.M1_SKIN_YCRCB))
    output = run_analysis(blue, params)
    assert output.result.status == QualityStatus.INVALIDE
    assert output.lesion is None and output.result.reported_percent is None


def test_exclusion_mask_at_original_resolution():
    case = generate_case(SyntheticParams(width=1280, height=960, plaque_radius_px=(36, 80)))
    params = AnalysisParams(preprocessing=PreprocessingParams(max_side=640))
    exclusion = np.zeros(case.body_mask.shape, dtype=bool)
    exclusion[:, :100] = True
    output = run_analysis(case.rgb, params, exclusion_mask=exclusion)
    assert output.exclusion_mask.shape == (480, 640)
    assert output.area.excluded_px > 0
    assert output.result.scale_to_original == pytest.approx(0.5)


def test_analyze_bytes(light_case):
    loaded, output = analyze_bytes(encode(light_case.rgb, "PNG"))
    assert loaded.format == "PNG"
    assert output.result.reported_percent is not None


def test_achromatic_image_is_flagged(light_case):
    gray = np.repeat(light_case.rgb.mean(axis=2, keepdims=True).astype(np.uint8), 3, axis=2)
    codes = {issue.code for issue in run_analysis(gray).result.issues}
    assert "IMG_ACHROMATIQUE" in codes


def test_params_hash_and_immutability():
    a, b = AnalysisParams(), AnalysisParams()
    assert params_hash(a) == params_hash(b)
    other = AnalysisParams(body=BodySegmentationParams(method=BodyMethod.M1_SKIN_YCRCB))
    assert params_hash(a) != params_hash(other)
    with pytest.raises(ValidationError):
        a.preprocessing.max_side = 10  # type: ignore[misc]


def test_perturbed_case_runs(perturbed_case):
    result = run_analysis(perturbed_case.rgb).result
    assert result.status != QualityStatus.INVALIDE
    assert result.reported_percent is not None

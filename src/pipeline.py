"""Orchestration du pipeline d'analyse (définition unique de l'enchaînement).

    image → prétraitement → membre M → zone L (dans M) → P = 100·|L|/|M| → statut

L'interface appelle les étapes une par une (``preprocess``, ``segment_body``,
``segment_lesion``, ``compute_area``) ; les scripts et les tests d'intégration
appellent :func:`run_analysis` de bout en bout.

Règle de présentation (document 06 §7) : si le statut global est INVALIDE, le
pourcentage n'est **pas** présenté comme résultat (``reported_percent = None``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

import config
from src.area_calculation import compute_area
from src.body_segmentation import BodySegmentationResult, segment_body
from src.color_spaces import ensure_rgb_uint8
from src.exceptions import CalculationError, MaskConsistencyError
from src.image_loader import LoadedImage, load_image_bytes
from src.image_preprocessing import PreprocessedImage, preprocess
from src.lesion_segmentation import LesionSegmentationResult, segment_lesion
from src.models import (
    AnalysisParams,
    AnalysisResult,
    AreaResult,
    QualityIssue,
    QualityStatus,
    Severity,
)
from src.quality_control import (
    ImageIndicators,
    area_quality_issues,
    image_indicators,
    image_quality_issues,
    status_from_issues,
    worst_status,
)
from src.utilities import library_versions, new_analysis_id, params_hash, timed, utc_timestamp


@dataclass(frozen=True)
class AnalysisOutput:
    """Sorties complètes d'une analyse (tableaux compris), pour l'affichage et l'évaluation.

    ``area`` contient la mesure brute même si le statut est INVALIDE (usage interne,
    p. ex. évaluation) ; ``result`` applique la règle de présentation.
    """

    result: AnalysisResult
    preprocessed: PreprocessedImage
    indicators: ImageIndicators
    body: BodySegmentationResult
    lesion: LesionSegmentationResult | None
    area: AreaResult | None
    exclusion_mask: np.ndarray | None


def _resize_exclusion(
    exclusion: np.ndarray, working_shape: tuple[int, int], original_shape: tuple[int, int]
) -> np.ndarray:
    """Ramène un masque d'exclusion à la résolution de travail (plus proche voisin)."""
    if exclusion.shape == working_shape:
        return exclusion.astype(bool)
    if exclusion.shape == original_shape:
        resized = cv2.resize(exclusion.astype(np.uint8), (working_shape[1], working_shape[0]),
                             interpolation=cv2.INTER_NEAREST)
        return resized > 0
    raise MaskConsistencyError(
        "Le masque d'exclusion n'a ni les dimensions de l'image d'origine ni celles de "
        "l'image de travail.",
        f"{exclusion.shape}",
    )


def _import_issues(rgb: np.ndarray, notes: tuple[str, ...]) -> list[QualityIssue]:
    issues = [
        QualityIssue(stage="image", code="IMPORT_NOTE", severity=Severity.INFO, message_fr=note)
        for note in notes
    ]
    if np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 1], rgb[..., 2]):
        issues.append(QualityIssue(
            stage="image", code="IMG_ACHROMATIQUE", severity=Severity.WARNING,
            message_fr="Image sans information de couleur : la segmentation colorimétrique "
                       "n'est pas pertinente.",
        ))
    return issues


def run_analysis(
    rgb: np.ndarray,
    params: AnalysisParams | None = None,
    exclusion_mask: np.ndarray | None = None,
    import_notes: tuple[str, ...] = (),
    seed: int = config.RANDOM_SEED,
) -> AnalysisOutput:
    """Analyse complète d'une image RGB ``uint8`` déjà chargée et validée."""
    params = params or AnalysisParams()
    rgb = ensure_rgb_uint8(rgb)
    timings: dict[str, float] = {}

    with timed(timings, "pretraitement"):
        pre = preprocess(rgb, params.preprocessing)
    with timed(timings, "membre"):
        body = segment_body(pre.rgb, params.body, params.quality.body, seed=seed)

    body_nonempty = bool(body.mask.any())
    indicators = image_indicators(pre.rgb, body.mask if body_nonempty else None,
                                  params.quality.image)
    image_issues = _import_issues(pre.rgb, import_notes)
    image_issues += image_quality_issues(indicators, params.quality.image)
    if pre.color_modified:
        image_issues.append(QualityIssue(
            stage="image", code="COULEURS_MODIFIEES", severity=Severity.INFO,
            message_fr="Une option de prétraitement modifie les couleurs : les seuils "
                       "colorimétriques s'appliquent à l'image transformée.",
        ))

    lesion: LesionSegmentationResult | None = None
    area: AreaResult | None = None
    area_issues: list[QualityIssue] = []
    exclusion_work: np.ndarray | None = None
    if exclusion_mask is not None:
        exclusion_work = _resize_exclusion(exclusion_mask, pre.rgb.shape[:2], pre.original_shape)

    if body_nonempty:
        with timed(timings, "zone"):
            lesion = segment_lesion(pre.rgb, body.mask, params.lesion, params.quality.lesion,
                                    seed=seed)
        with timed(timings, "surface"):
            try:
                area = compute_area(body.mask, lesion.mask, exclusion_work)
                area_issues = area_quality_issues(area, params.quality.lesion)
            except CalculationError as exc:
                area_issues = [QualityIssue(stage="surface", code="SURFACE_INDEFINIE",
                                            severity=Severity.BLOCKING, message_fr=exc.message_fr)]

    statuses = [status_from_issues(image_issues), body.status, status_from_issues(area_issues)]
    if lesion is not None:
        statuses.append(lesion.status)
    status = worst_status(*statuses)
    issues = tuple(image_issues) + body.issues + (lesion.issues if lesion else ()) + tuple(
        area_issues
    )
    reportable = status != QualityStatus.INVALIDE and area is not None
    result = AnalysisResult(
        analysis_id=new_analysis_id(),
        timestamp_utc=utc_timestamp(),
        library_versions=library_versions(),
        params=params,
        params_hash=params_hash(params),
        working_size=(int(pre.rgb.shape[1]), int(pre.rgb.shape[0])),
        scale_to_original=pre.scale,
        status=status,
        issues=issues,
        area=area if reportable else None,
        reported_percent=area.percent if reportable and area else None,
        reported_interval=(area.percent_low, area.percent_high) if reportable and area else None,
        reference_ita_deg=lesion.reference.ita_deg if lesion else None,
        timings_ms=timings,
    )
    return AnalysisOutput(result=result, preprocessed=pre, indicators=indicators, body=body,
                          lesion=lesion, area=area, exclusion_mask=exclusion_work)


def analyze_bytes(
    data: bytes,
    params: AnalysisParams | None = None,
    exclusion_mask: np.ndarray | None = None,
    seed: int = config.RANDOM_SEED,
) -> tuple[LoadedImage, AnalysisOutput]:
    """Charge, valide puis analyse une image fournie sous forme binaire."""
    params = params or AnalysisParams()
    loaded = load_image_bytes(data, params.limits)
    output = run_analysis(loaded.rgb, params, exclusion_mask=exclusion_mask,
                          import_notes=loaded.warnings, seed=seed)
    return loaded, output

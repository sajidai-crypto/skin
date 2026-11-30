"""Contrôle qualité : indicateurs, motifs et statuts (VALIDE / À VÉRIFIER / INVALIDE).

Le contrôle qualité évalue la **fiabilité probable** d'un résultat ; il ne
bloque pas le calcul (contrairement à la validation des entrées). Les seuils
sont des heuristiques configurables (``models.QualityThresholds``), non calibrées
sur des images réelles.

Règle du statut global (document 06 §7) : le pire des statuts de chaque étape,
avec INVALIDE > À VÉRIFIER > VALIDE.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from src.color_spaces import rgb_to_lab
from src.models import (
    AreaResult,
    BodyQualityThresholds,
    ImageQualityThresholds,
    LesionQualityThresholds,
    QualityIssue,
    QualityStatus,
    Severity,
)


# ---------------------------------------------------------------------------
# Statuts
# ---------------------------------------------------------------------------
def status_from_issues(issues: Iterable[QualityIssue]) -> QualityStatus:
    """Statut d'une étape : bloquant → INVALIDE, avertissement → À VÉRIFIER, sinon VALIDE."""
    status = QualityStatus.VALIDE
    for issue in issues:
        if issue.severity == Severity.BLOCKING:
            return QualityStatus.INVALIDE
        if issue.severity == Severity.WARNING:
            status = QualityStatus.A_VERIFIER
    return status


def worst_status(*statuses: QualityStatus) -> QualityStatus:
    """Pire statut (VALIDE si aucun statut n'est fourni)."""
    return max(statuses, key=lambda s: s.rank, default=QualityStatus.VALIDE)


def _issue(
    stage: str,
    code: str,
    severity: Severity,
    message: str,
    value: float | None = None,
    threshold: float | None = None,
) -> QualityIssue:
    return QualityIssue(
        stage=stage,
        code=code,
        severity=severity,
        message_fr=message,
        value=None if value is None else float(value),
        threshold=None if threshold is None else float(threshold),
    )


# ---------------------------------------------------------------------------
# Image (exposition, netteté)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ImageIndicators:
    """Indicateurs d'exposition (sur le membre s'il est connu) et de netteté (image entière)."""

    mean_l: float
    underexposed_fraction: float
    overexposed_fraction: float
    sharpness: float
    within_body: bool


def image_indicators(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    thresholds: ImageQualityThresholds,
) -> ImageIndicators:
    """Calcule les indicateurs du document 06 §1.1.

    Si ``mask`` est fourni et non vide, l'exposition est mesurée **dans le membre**
    (c'est l'exposition de la peau qui compte, pas celle du fond).
    """
    within = mask is not None and bool(mask.any())
    region = mask if within else np.ones(rgb.shape[:2], dtype=bool)
    lab = rgb_to_lab(rgb)
    max_channel = rgb.max(axis=2)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return ImageIndicators(
        mean_l=float(lab[..., 0][region].mean()),
        underexposed_fraction=float(
            (max_channel[region] / 255.0 < thresholds.underexposed_v).mean()
        ),
        overexposed_fraction=float(
            (max_channel[region] >= thresholds.overexposed_level).mean()
        ),
        sharpness=float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        within_body=within,
    )


def image_quality_issues(
    ind: ImageIndicators, thresholds: ImageQualityThresholds
) -> list[QualityIssue]:
    """Motifs liés à l'exposition et à la netteté."""
    where = "dans le membre" if ind.within_body else "dans l'image"
    issues: list[QualityIssue] = []
    t = thresholds
    if ind.mean_l < t.mean_l_invalid_low:
        issues.append(_issue("image", "IMG_TROP_SOMBRE", Severity.BLOCKING,
                             f"Luminosité moyenne très faible {where}.", ind.mean_l,
                             t.mean_l_invalid_low))
    elif ind.mean_l < t.mean_l_warn_low:
        issues.append(_issue("image", "IMG_SOMBRE", Severity.WARNING,
                             f"Luminosité moyenne faible {where}.", ind.mean_l, t.mean_l_warn_low))
    elif ind.mean_l > t.mean_l_warn_high:
        issues.append(_issue("image", "IMG_CLAIRE", Severity.WARNING,
                             f"Luminosité moyenne élevée {where}.", ind.mean_l, t.mean_l_warn_high))
    if ind.underexposed_fraction > t.underexposed_invalid:
        issues.append(_issue("image", "IMG_SOUS_EXPOSEE", Severity.BLOCKING,
                             f"Sous-exposition massive {where}.", ind.underexposed_fraction,
                             t.underexposed_invalid))
    elif ind.underexposed_fraction > t.underexposed_warn:
        issues.append(_issue("image", "IMG_SOUS_EXPOSITION", Severity.WARNING,
                             f"Part importante de pixels sous-exposés {where}.",
                             ind.underexposed_fraction, t.underexposed_warn))
    if ind.overexposed_fraction > t.overexposed_invalid:
        issues.append(_issue("image", "IMG_SUREXPOSEE", Severity.BLOCKING,
                             f"Surexposition massive {where}.", ind.overexposed_fraction,
                             t.overexposed_invalid))
    elif ind.overexposed_fraction > t.overexposed_warn:
        issues.append(_issue("image", "IMG_SUREXPOSITION", Severity.WARNING,
                             f"Part importante de pixels surexposés {where}.",
                             ind.overexposed_fraction, t.overexposed_warn))
    if ind.sharpness < t.sharpness_warn:
        issues.append(_issue("image", "IMG_FLOUE", Severity.WARNING,
                             "Image probablement floue (faible variance du laplacien).",
                             ind.sharpness, t.sharpness_warn))
    return issues


# ---------------------------------------------------------------------------
# Membre
# ---------------------------------------------------------------------------
def body_quality_issues(
    *,
    area_ratio: float,
    n_significant_components: int,
    solidity_value: float,
    iou_m1_m2: float | None,
    fallback: str | None,
    thresholds: BodyQualityThresholds,
) -> list[QualityIssue]:
    """Motifs du contrôle qualité du membre (document 06 §3.5).

    L'exposition dans le membre est traitée par :func:`image_quality_issues`
    (indicateurs recalculés à l'intérieur du membre), pour éviter les doublons.
    """
    t = thresholds
    issues: list[QualityIssue] = []
    if area_ratio <= 0.0:
        issues.append(_issue("membre", "MEMBRE_VIDE", Severity.BLOCKING,
                             "Aucun membre détecté : le pourcentage ne peut pas être calculé."))
        return issues
    if area_ratio < t.area_ratio_invalid:
        issues.append(_issue("membre", "MEMBRE_TROP_PETIT", Severity.BLOCKING,
                             "Le membre détecté occupe une part trop faible de l'image.",
                             area_ratio, t.area_ratio_invalid))
    elif area_ratio < t.area_ratio_warn_low:
        issues.append(_issue("membre", "MEMBRE_PETIT", Severity.WARNING,
                             "Le membre détecté occupe une faible part de l'image.",
                             area_ratio, t.area_ratio_warn_low))
    elif area_ratio > t.area_ratio_warn_high:
        issues.append(_issue("membre", "MEMBRE_PLEIN_CADRE", Severity.WARNING,
                             "Le membre occupe tout le cadre : la référence est l'image entière.",
                             area_ratio, t.area_ratio_warn_high))
    if n_significant_components > 1:
        issues.append(_issue("membre", "MEMBRE_MULTI_REGIONS", Severity.WARNING,
                             "Plusieurs régions de peau significatives avant sélection : "
                             "vérifiez que la bonne région a été retenue.",
                             n_significant_components, 1))
    if solidity_value < t.solidity_warn:
        issues.append(_issue("membre", "MEMBRE_FORME_IRREGULIERE", Severity.WARNING,
                             "Forme du membre très irrégulière (solidité faible).",
                             solidity_value, t.solidity_warn))
    if iou_m1_m2 is not None and iou_m1_m2 < t.iou_m1_m2_warn:
        issues.append(_issue("membre", "MEMBRE_DESACCORD_METHODES", Severity.WARNING,
                             "Désaccord entre la règle de peau (M1) et le modèle de fond (M2).",
                             iou_m1_m2, t.iou_m1_m2_warn))
    if fallback is not None:
        issues.append(_issue("membre", "MEMBRE_REPLI", Severity.INFO,
                             f"Initialisation de repli utilisée pour GrabCut : {fallback}."))
    return issues


# ---------------------------------------------------------------------------
# Zone candidate et surface
# ---------------------------------------------------------------------------
def lesion_quality_issues(
    *,
    n_components: int,
    separability: float | None,
    separability_min: float,
    reference_fallback: bool,
    thresholds: LesionQualityThresholds,
) -> list[QualityIssue]:
    """Motifs liés à la segmentation de la zone (document 06 §4.7)."""
    issues: list[QualityIssue] = []
    if n_components > thresholds.components_warn:
        issues.append(_issue("zone", "ZONE_FRAGMENTEE", Severity.WARNING,
                             "Masque très fragmenté (bruit ou texture).", n_components,
                             thresholds.components_warn))
    if separability is not None and separability < separability_min:
        issues.append(_issue("zone", "ZONE_SEPARATION_FAIBLE", Severity.WARNING,
                             "Séparation peu nette entre la zone candidate et la peau.",
                             separability, separability_min))
    if reference_fallback:
        issues.append(_issue("zone", "REFERENCE_REPLI", Severity.WARNING,
                             "Membre trop petit pour éroder la référence : la peau de "
                             "référence inclut le bord du membre."))
    return issues


def method_agreement_issue(
    dice_value: float, thresholds: LesionQualityThresholds
) -> QualityIssue | None:
    """Motif « forte instabilité selon la méthode » si Dice(B, C) est trop faible."""
    if dice_value < thresholds.method_dice_warn:
        return _issue("zone", "ZONE_INSTABLE_METHODES", Severity.WARNING,
                      "Forte instabilité du masque selon la méthode (Dice entre B et C faible).",
                      dice_value, thresholds.method_dice_warn)
    return None


def area_quality_issues(
    area: AreaResult, thresholds: LesionQualityThresholds
) -> list[QualityIssue]:
    """Motifs liés au résultat du calcul (document 06 §4.7 et §6.1)."""
    issues: list[QualityIssue] = []
    if area.lesion_px == 0:
        issues.append(_issue("surface", "ZONE_AUCUNE", Severity.INFO,
                             "Aucune zone candidate détectée avec ces paramètres "
                             "(ce n'est pas une « absence de lésion »)."))
    elif area.percent > thresholds.percent_warn:
        issues.append(_issue("surface", "ZONE_ETENDUE", Severity.WARNING,
                             "Zone candidate étendue : la peau de référence est possiblement "
                             "biaisée vers la lésion.", area.percent, thresholds.percent_warn))
    if area.excluded_fraction > thresholds.exclusion_fraction_warn:
        issues.append(_issue("surface", "EXCLUSION_IMPORTANTE", Severity.WARNING,
                             "Une part importante du membre est exclue du calcul.",
                             area.excluded_fraction, thresholds.exclusion_fraction_warn))
    return issues

"""Modèles Pydantic : paramètres, indicateurs de qualité et résultats sérialisables.

Conventions (voir ``documentation/phase_A/05_architecture.md`` §5) :

- tous les modèles sont **immuables** (``frozen=True``) et refusent les champs
  inconnus (``extra="forbid"``) : ils sont hachables, comparables et utilisables
  comme clés de cache ;
- les valeurs par défaut sont celles du document 06 (stratégie algorithmique).
  Ce sont des **valeurs provisoires**, non calibrées sur des images réelles ;
- les objets contenant des tableaux NumPy (images, masques) ne sont pas des
  modèles Pydantic : ce sont des ``dataclasses`` définies dans les modules qui
  les produisent.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

import config


class FrozenModel(BaseModel):
    """Base commune : immuable, champs inconnus refusés."""

    model_config = ConfigDict(frozen=True, extra="forbid")


def _check_odd(value: int, name: str) -> int:
    if value % 2 == 0:
        raise ValueError(f"{name} doit être impair (reçu : {value}).")
    return value


# ---------------------------------------------------------------------------
# Énumérations
# ---------------------------------------------------------------------------
class QualityStatus(StrEnum):
    """Statut de qualité d'une étape ou d'une analyse."""

    VALIDE = "VALIDE"
    A_VERIFIER = "À VÉRIFIER"
    INVALIDE = "INVALIDE"

    @property
    def rank(self) -> int:
        """Gravité croissante : VALIDE < À VÉRIFIER < INVALIDE."""
        return _STATUS_RANK[self]


_STATUS_RANK = {
    QualityStatus.VALIDE: 0,
    QualityStatus.A_VERIFIER: 1,
    QualityStatus.INVALIDE: 2,
}


class Severity(StrEnum):
    """Gravité d'un motif de contrôle qualité."""

    INFO = "info"
    WARNING = "warning"
    BLOCKING = "blocking"


class DenoiseMethod(StrEnum):
    NONE = "aucun"
    MEDIAN = "median"
    GAUSSIAN = "gaussien"
    BILATERAL = "bilateral"


class BodyMethod(StrEnum):
    """Méthodes de segmentation du membre (document 06 §3)."""

    M1_SKIN_YCRCB = "M1"
    M2_BACKGROUND_MODEL = "M2"
    M3_GRABCUT_HYBRID = "M3"


class LesionMethod(StrEnum):
    """Méthodes de segmentation de la zone candidate (document 06 §4)."""

    A_HSV_FIXED = "A"
    B_LAB = "B"
    C_COMBINED = "C"
    D_KMEANS = "D"


class LabMode(StrEnum):
    ADAPTIVE = "adaptatif"
    ABSOLUTE = "absolu"


# ---------------------------------------------------------------------------
# Importation et prétraitement
# ---------------------------------------------------------------------------
class ImageLimits(FrozenModel):
    """Limites techniques d'importation (document 06 §1)."""

    max_upload_mb: int = Field(config.MAX_UPLOAD_MB, ge=1, le=200)
    min_side: int = Field(config.MIN_IMAGE_SIDE_PX, ge=16, le=4096)
    # Plafonné sous la limite propre de Pillow (≈ 89 Mpx) pour que notre contrôle
    # explicite s'applique toujours avant le garde-fou de la bibliothèque.
    max_pixels: int = Field(config.MAX_IMAGE_PIXELS, ge=10_000, le=89_000_000)
    max_aspect_ratio: float = Field(config.MAX_ASPECT_RATIO, ge=1.0, le=50.0)
    uniform_std_max: float = Field(config.UNIFORM_IMAGE_STD_MAX, ge=0.0, le=50.0)


class PreprocessingParams(FrozenModel):
    """Prétraitement (document 06 §2). Les options qui modifient les couleurs
    sont désactivées par défaut, car la segmentation exploite les couleurs d'origine."""

    max_side: int = Field(config.WORKING_MAX_SIDE_PX, ge=128, le=4096)
    denoise_method: DenoiseMethod = DenoiseMethod.MEDIAN
    median_ksize: int = Field(3, ge=3, le=15)
    gaussian_sigma: float = Field(1.0, gt=0.0, le=10.0)
    bilateral_d: int = Field(7, ge=3, le=25)
    bilateral_sigma_color: float = Field(40.0, gt=0.0, le=200.0)
    bilateral_sigma_space: float = Field(7.0, gt=0.0, le=50.0)
    clahe_enabled: bool = False
    clahe_clip: float = Field(2.0, gt=0.0, le=20.0)
    clahe_tiles: int = Field(8, ge=2, le=32)
    gray_world_enabled: bool = False
    gamma: float = Field(1.0, ge=0.2, le=5.0)

    @field_validator("median_ksize")
    @classmethod
    def _median_odd(cls, value: int) -> int:
        return _check_odd(value, "median_ksize")

    @property
    def modifies_colors(self) -> bool:
        """Vrai si une option modifiant la distribution des couleurs est active."""
        return self.clahe_enabled or self.gray_world_enabled or self.gamma != 1.0


# ---------------------------------------------------------------------------
# Segmentation du membre
# ---------------------------------------------------------------------------
class BodyRefinementParams(FrozenModel):
    """Post-traitement du masque du membre (document 06 §3.4)."""

    close_px: int = Field(15, ge=0, le=101)
    open_px: int = Field(7, ge=0, le=101)
    keep_multi_regions: bool = False
    multi_region_min_ratio: float = Field(0.30, gt=0.0, le=1.0)
    fill_holes: bool = True
    median_ksize: int = Field(5, ge=1, le=31)

    @field_validator("median_ksize")
    @classmethod
    def _median_odd(cls, value: int) -> int:
        return _check_odd(value, "median_ksize")


class BodySegmentationParams(FrozenModel):
    """Segmentation du membre (document 06 §3)."""

    method: BodyMethod = BodyMethod.M3_GRABCUT_HYBRID
    # M1 — règle de peau YCrCb (Chai & Ngan, 1999), valeurs 8 bits.
    cr_min: int = Field(133, ge=0, le=255)
    cr_max: int = Field(173, ge=0, le=255)
    cb_min: int = Field(77, ge=0, le=255)
    cb_max: int = Field(127, ge=0, le=255)
    use_hsv_intersection: bool = False
    hsv_hue_start_deg: float = Field(340.0, ge=0.0, lt=360.0)
    hsv_hue_end_deg: float = Field(50.0, ge=0.0, lt=360.0)
    hsv_s_min: float = Field(0.10, ge=0.0, le=1.0)
    hsv_s_max: float = Field(0.70, ge=0.0, le=1.0)
    # M2 — modèle de fond estimé sur la bordure.
    border_ratio: float = Field(0.04, gt=0.0, le=0.25)
    n_bg_clusters: int = Field(2, ge=1, le=5)
    delta_e_min: float = Field(10.0, ge=0.0, le=100.0)
    # M3 — GrabCut hybride.
    grabcut_iter: int = Field(5, ge=1, le=20)
    grabcut_max_side: int = Field(config.GRABCUT_MAX_SIDE_PX, ge=128, le=2048)
    sure_fg_erosion_ratio: float = Field(0.02, ge=0.0, le=0.2)
    rect_margin_ratio: float = Field(0.05, ge=0.0, le=0.45)
    # Rectangle d'intérêt facultatif (x, y, largeur, hauteur) en pixels de travail.
    roi: tuple[int, int, int, int] | None = None
    refine: BodyRefinementParams = Field(default_factory=BodyRefinementParams)

    @model_validator(mode="after")
    def _check_ranges(self) -> BodySegmentationParams:
        if self.cr_min > self.cr_max or self.cb_min > self.cb_max:
            raise ValueError("Plages YCrCb invalides : minimum supérieur au maximum.")
        if self.hsv_s_min > self.hsv_s_max:
            raise ValueError("Plage de saturation invalide : minimum supérieur au maximum.")
        if self.roi is not None and (self.roi[2] <= 0 or self.roi[3] <= 0):
            raise ValueError("Le rectangle d'intérêt doit avoir une largeur et une hauteur > 0.")
        return self


# ---------------------------------------------------------------------------
# Segmentation de la zone candidate
# ---------------------------------------------------------------------------
class ReferenceSkinParams(FrozenModel):
    """Peau de référence (document 06 §4.1)."""

    erosion_px: int = Field(5, ge=0, le=50)
    exclusion_z: float = Field(2.0, gt=0.0, le=10.0)
    # Plancher numérique de σ̂ (unités CIE) : évite une division par ~0 sur une
    # peau parfaitement uniforme (images synthétiques). Sans effet sur une photo réelle.
    min_sigma: float = Field(0.5, gt=0.0, le=10.0)
    specular_v_min: float = Field(0.97, ge=0.0, le=1.0)
    specular_s_max: float = Field(0.08, ge=0.0, le=1.0)
    specular_local_std_max: float = Field(3.0, gt=0.0, le=50.0)
    specular_window: int = Field(7, ge=3, le=31)

    @field_validator("specular_window")
    @classmethod
    def _window_odd(cls, value: int) -> int:
        return _check_odd(value, "specular_window")


class HsvParams(FrozenModel):
    """Méthode A — seuillage HSV fixe (plage de teinte circulaire)."""

    hue_start_deg: float = Field(330.0, ge=0.0, lt=360.0)
    hue_end_deg: float = Field(20.0, ge=0.0, lt=360.0)
    s_min: float = Field(0.15, ge=0.0, le=1.0)
    s_max: float = Field(1.0, ge=0.0, le=1.0)
    v_min: float = Field(0.25, ge=0.0, le=1.0)
    v_max: float = Field(1.0, ge=0.0, le=1.0)


class LabParams(FrozenModel):
    """Méthode B — Lab adaptatif (z-scores) ou absolu."""

    mode: LabMode = LabMode.ADAPTIVE
    k_a: float = Field(2.0, gt=0.0, le=20.0)
    include_scales: bool = False
    k_l: float = Field(2.0, gt=0.0, le=20.0)
    a_min: float = Field(20.0, ge=-128.0, le=127.0)
    l_min: float = Field(20.0, ge=0.0, le=100.0)
    l_max: float = Field(95.0, ge=0.0, le=100.0)


class CombinedParams(FrozenModel):
    """Méthode C — score combiné érythème + squames + texture."""

    w_erythema: float = Field(0.60, ge=0.0, le=1.0)
    w_scale: float = Field(0.25, ge=0.0, le=1.0)
    w_texture: float = Field(0.15, ge=0.0, le=1.0)
    z_max: float = Field(6.0, gt=0.0, le=50.0)
    texture_window: int = Field(7, ge=3, le=31)
    smoothing_sigma: float = Field(1.5, ge=0.0, le=10.0)
    tau_min: float = Field(1.5, ge=0.0, le=50.0)
    separability_min: float = Field(0.5, ge=0.0, le=1.0)

    @field_validator("texture_window")
    @classmethod
    def _window_odd(cls, value: int) -> int:
        return _check_odd(value, "texture_window")

    @model_validator(mode="after")
    def _weights_positive(self) -> CombinedParams:
        if self.w_erythema + self.w_scale + self.w_texture <= 0.0:
            raise ValueError("La somme des poids du score combiné doit être > 0.")
        return self


class KMeansParams(FrozenModel):
    """Méthode D — K-means dans Lab normalisé par la peau de référence."""

    k: int = Field(3, ge=2, le=5)
    attempts: int = Field(3, ge=1, le=10)
    k_a: float = Field(2.0, gt=0.0, le=20.0)
    k_l: float = Field(2.0, gt=0.0, le=20.0)
    max_fit_pixels: int = Field(200_000, ge=1_000, le=5_000_000)


class LesionRefinementParams(FrozenModel):
    """Post-traitement de la zone candidate (document 06 §4.6)."""

    open_px: int = Field(3, ge=0, le=51)
    close_px: int = Field(5, ge=0, le=51)
    fill_holes_max_px: int = Field(200, ge=0, le=100_000)
    min_component_px: int = Field(100, ge=0, le=1_000_000)
    shadow_filter: bool = True
    shadow_l_sigma: float = Field(2.0, gt=0.0, le=10.0)
    specular_filter: bool = True
    specular_fraction_max: float = Field(0.5, gt=0.0, le=1.0)
    filiform_filter: bool = True
    filiform_eccentricity: float = Field(0.98, gt=0.0, le=1.0)
    filiform_minor_axis_px: float = Field(4.0, ge=0.0, le=100.0)
    border_filter: bool = True
    border_band_px: int = Field(5, ge=1, le=100)


class LesionSegmentationParams(FrozenModel):
    """Segmentation de la zone candidate (document 06 §4)."""

    method: LesionMethod = LesionMethod.C_COMBINED
    reference: ReferenceSkinParams = Field(default_factory=ReferenceSkinParams)
    hsv: HsvParams = Field(default_factory=HsvParams)
    lab: LabParams = Field(default_factory=LabParams)
    combined: CombinedParams = Field(default_factory=CombinedParams)
    kmeans: KMeansParams = Field(default_factory=KMeansParams)
    refine: LesionRefinementParams = Field(default_factory=LesionRefinementParams)


# ---------------------------------------------------------------------------
# Descripteurs pour la classification
# ---------------------------------------------------------------------------
class DescriptorParams(FrozenModel):
    """Descripteurs traditionnels (couleur, texture, forme) — amendement 07 §5.

    Valeurs usuelles de la littérature, non optimisées sur les données d'étude.
    """

    lbp_radii: tuple[int, ...] = (1, 2, 3)
    lbp_points_per_radius: int = Field(8, ge=4, le=16)
    glcm_levels: int = Field(32, ge=8, le=256)
    glcm_distances: tuple[int, ...] = (1, 2, 4)
    gabor_wavelengths_px: tuple[float, ...] = (4.0, 8.0, 16.0)
    gabor_orientations: int = Field(4, ge=1, le=16)
    min_region_px: int = Field(64, ge=1, le=100_000)

    @model_validator(mode="after")
    def _check_tuples(self) -> DescriptorParams:
        if not self.lbp_radii or min(self.lbp_radii) < 1:
            raise ValueError("lbp_radii doit contenir des rayons ≥ 1.")
        if not self.glcm_distances or min(self.glcm_distances) < 1:
            raise ValueError("glcm_distances doit contenir des distances ≥ 1.")
        if not self.gabor_wavelengths_px or min(self.gabor_wavelengths_px) < 2.0:
            raise ValueError("Les longueurs d'onde de Gabor doivent être ≥ 2 px.")
        return self


# ---------------------------------------------------------------------------
# Seuils du contrôle qualité (heuristiques configurables)
# ---------------------------------------------------------------------------
class ImageQualityThresholds(FrozenModel):
    """Indicateurs d'exposition et de netteté (document 06 §1.1)."""

    mean_l_warn_low: float = 30.0
    mean_l_warn_high: float = 85.0
    mean_l_invalid_low: float = 15.0
    underexposed_v: float = 0.08
    underexposed_warn: float = 0.25
    underexposed_invalid: float = 0.60
    overexposed_level: int = 250
    overexposed_warn: float = 0.15
    overexposed_invalid: float = 0.50
    sharpness_warn: float = 20.0


class BodyQualityThresholds(FrozenModel):
    """Contrôle qualité du membre (document 06 §3.5)."""

    area_ratio_invalid: float = 0.02
    area_ratio_warn_low: float = 0.05
    area_ratio_warn_high: float = 0.98
    significant_component_ratio: float = 0.01
    solidity_warn: float = 0.6
    iou_m1_m2_warn: float = 0.5


class LesionQualityThresholds(FrozenModel):
    """Contrôle qualité de la zone et du calcul (document 06 §4.7 et §6.1)."""

    percent_warn: float = 50.0
    components_warn: int = 200
    method_dice_warn: float = 0.3
    exclusion_fraction_warn: float = 0.20


class QualityThresholds(FrozenModel):
    image: ImageQualityThresholds = Field(default_factory=ImageQualityThresholds)
    body: BodyQualityThresholds = Field(default_factory=BodyQualityThresholds)
    lesion: LesionQualityThresholds = Field(default_factory=LesionQualityThresholds)


class AnalysisParams(FrozenModel):
    """Ensemble des paramètres d'une analyse (empreinte = clé de reproductibilité)."""

    limits: ImageLimits = Field(default_factory=ImageLimits)
    preprocessing: PreprocessingParams = Field(default_factory=PreprocessingParams)
    body: BodySegmentationParams = Field(default_factory=BodySegmentationParams)
    lesion: LesionSegmentationParams = Field(default_factory=LesionSegmentationParams)
    quality: QualityThresholds = Field(default_factory=QualityThresholds)


# ---------------------------------------------------------------------------
# Résultats sérialisables
# ---------------------------------------------------------------------------
class QualityIssue(FrozenModel):
    """Motif de contrôle qualité, affiché à l'utilisateur et exporté."""

    stage: str              # « image », « membre », « zone », « surface »
    code: str
    severity: Severity
    message_fr: str
    value: float | None = None
    threshold: float | None = None


class AreaResult(FrozenModel):
    """Résultat du calcul de surface (document 06 §6), en pixels de travail."""

    body_px: int = Field(ge=1)
    lesion_px: int = Field(ge=0)
    percent: float = Field(ge=0.0, le=100.0)
    percent_low: float = Field(ge=0.0, le=100.0)
    percent_high: float = Field(ge=0.0, le=100.0)
    n_components: int = Field(ge=0)
    mean_component_px: float = Field(ge=0.0)
    max_component_px: int = Field(ge=0)
    removed_outside_px: int = Field(ge=0)
    excluded_px: int = Field(0, ge=0)
    excluded_fraction: float = Field(0.0, ge=0.0, le=1.0)


class AnalysisResult(FrozenModel):
    """Résultat complet d'une analyse, prêt pour l'export JSON.

    Ne contient **aucun** nom de fichier ni métadonnée d'image : l'identifiant est
    aléatoire. Si le statut est INVALIDE, ``area`` et ``reported_percent`` valent
    ``None`` (le pourcentage n'est pas présenté comme résultat).
    """

    analysis_id: str
    timestamp_utc: str
    app_name: str = config.APP_NAME
    app_version: str = config.APP_VERSION
    library_versions: dict[str, str]
    params: AnalysisParams
    params_hash: str
    working_size: tuple[int, int]      # (largeur, hauteur) en pixels de travail
    scale_to_original: float
    status: QualityStatus
    issues: tuple[QualityIssue, ...]
    area: AreaResult | None
    reported_percent: float | None
    reported_interval: tuple[float, float] | None
    reference_ita_deg: float | None    # indicateur descriptif de teinte, pas un phototype
    manual_correction: bool = False
    manual_changed_fraction: float | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    disclaimer: str = config.DISCLAIMER_SHORT

"""Segmentation du membre (région de référence, lésions comprises) — document 06 §3.

Trois méthodes :

- **M1** : règle de peau YCrCb (Chai & Ngan, 1999) — simple, mais dépendante du
  phototype et de l'éclairage ; les squames blanches et les plaques très rouges
  peuvent en sortir. Ce n'est qu'un indice ;
- **M2** : modèle de fond estimé sur la bordure (K-means dans Lab + distance ΔE₇₆
  + seuil d'Otsu avec plancher) — indépendant de la couleur de peau si le fond
  est raisonnablement uniforme ;
- **M3** (défaut) : GrabCut initialisé par l'accord et l'union de M1 et M2.

Le masque final est toujours **sans trou** (``refine_body_mask``), afin que les
lésions restent dans le dénominateur du pourcentage.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.filters import threshold_otsu

import config
from src.color_spaces import hue_in_range, rgb_to_hsv, rgb_to_lab, rgb_to_ycrcb
from src.exceptions import BodySegmentationError
from src.features import erode_mask
from src.mask_refinement import (
    component_areas,
    largest_component,
    refine_body_mask,
    solidity,
)
from src.models import (
    BodyMethod,
    BodyQualityThresholds,
    BodySegmentationParams,
    QualityIssue,
    QualityStatus,
)
from src.quality_control import body_quality_issues, status_from_issues

_KMEANS_MAX_SAMPLES = 20_000
# Couverture de M1 ∪ M2 au-delà de laquelle le membre est considéré plein cadre.
FULL_FRAME_COVERAGE = 0.95
FULL_FRAME_FALLBACK = "membre plein cadre (GrabCut non applicable)"


@dataclass(frozen=True)
class BodySegmentationResult:
    """Résultat de la segmentation du membre (masques à la résolution de travail)."""

    method: BodyMethod
    mask: np.ndarray                 # masque final raffiné (automatique)
    raw_mask: np.ndarray             # sortie brute de la méthode, avant raffinement
    m1: np.ndarray                   # règle de peau
    m2: np.ndarray                   # modèle de fond
    background_distance: np.ndarray  # carte ΔE₇₆ au fond (M2)
    background_threshold: float
    n_significant_components: int
    solidity: float
    iou_m1_m2: float | None
    fallback: str | None
    issues: tuple[QualityIssue, ...]
    status: QualityStatus

    @property
    def area_ratio(self) -> float:
        return float(self.mask.mean())


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------
def border_band(shape: tuple[int, int], ratio: float) -> np.ndarray:
    """Bande de bordure de largeur ``ratio`` × plus petit côté (au moins 1 pixel)."""
    height, width = shape
    width_px = max(1, round(ratio * min(height, width)))
    band = np.zeros((height, width), dtype=bool)
    band[:width_px, :] = True
    band[-width_px:, :] = True
    band[:, :width_px] = True
    band[:, -width_px:] = True
    return band


def roi_mask(shape: tuple[int, int], roi: tuple[int, int, int, int]) -> np.ndarray:
    """Masque du rectangle d'intérêt (x, y, largeur, hauteur), borné à l'image."""
    height, width = shape
    x, y, w, h = roi
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        raise BodySegmentationError("Le rectangle d'intérêt est en dehors de l'image.")
    out = np.zeros((height, width), dtype=bool)
    out[y0:y1, x0:x1] = True
    return out


def mask_iou(a: np.ndarray, b: np.ndarray) -> float | None:
    """IoU de deux masques (``None`` si les deux sont vides)."""
    union = int((a | b).sum())
    if union == 0:
        return None
    return int((a & b).sum()) / union


# ---------------------------------------------------------------------------
# M1 — règle de peau
# ---------------------------------------------------------------------------
def skin_mask_ycrcb(rgb: np.ndarray, params: BodySegmentationParams) -> np.ndarray:
    """Pixels « peau » selon les plages Cr/Cb (option : intersection avec une règle HSV)."""
    ycrcb = rgb_to_ycrcb(rgb)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]
    mask = (cr >= params.cr_min) & (cr <= params.cr_max) & (cb >= params.cb_min) & (
        cb <= params.cb_max
    )
    if params.use_hsv_intersection:
        hsv = rgb_to_hsv(rgb)
        mask &= hue_in_range(hsv[..., 0], params.hsv_hue_start_deg, params.hsv_hue_end_deg)
        mask &= (hsv[..., 1] >= params.hsv_s_min) & (hsv[..., 1] <= params.hsv_s_max)
    return mask


# ---------------------------------------------------------------------------
# M2 — modèle de fond
# ---------------------------------------------------------------------------
def background_model(
    lab: np.ndarray,
    params: BodySegmentationParams,
    skin_hint: np.ndarray | None = None,
    seed: int = config.RANDOM_SEED,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Masque M2, carte de distance au fond et seuil retenu.

    Les couleurs de la bande de bordure sont résumées par K-means (k_bg centres,
    ce qui tolère un fond bicolore ou une ombre portée). Les pixels de bordure
    classés « peau » par M1 sont exclus de l'estimation s'il en reste assez : un
    membre qui entre par le bord ne contamine pas ainsi le modèle de fond.
    """
    band = border_band(lab.shape[:2], params.border_ratio)
    sample_region = band
    if skin_hint is not None:
        non_skin = band & ~skin_hint
        if non_skin.sum() >= 0.2 * band.sum():
            sample_region = non_skin
    samples = lab[sample_region].astype(np.float32)
    if samples.shape[0] > _KMEANS_MAX_SAMPLES:
        rng = np.random.default_rng(seed)
        samples = samples[rng.choice(samples.shape[0], _KMEANS_MAX_SAMPLES, replace=False)]
    k = min(params.n_bg_clusters, samples.shape[0])
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, _, centers = cv2.kmeans(samples, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    flat = lab.reshape(-1, 1, 3).astype(np.float32)
    distances = np.linalg.norm(flat - centers.reshape(1, k, 3), axis=2).min(axis=1)
    distance_map = distances.reshape(lab.shape[:2]).astype(np.float32)

    if float(distance_map.max() - distance_map.min()) > 1e-6:
        otsu = float(threshold_otsu(distance_map))
    else:
        otsu = float(distance_map.max())
    threshold = max(otsu, params.delta_e_min)
    return distance_map > threshold, distance_map, threshold


# ---------------------------------------------------------------------------
# M3 — GrabCut hybride
# ---------------------------------------------------------------------------
def grabcut_hybrid(
    rgb: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
    params: BodySegmentationParams,
    seed: int = config.RANDOM_SEED,
) -> tuple[np.ndarray, str | None]:
    """GrabCut initialisé par M1 et M2 (document 06 §3.3).

    Initialisation : premier plan certain = érosion de la plus grande composante
    de M1 ∩ M2 ; premier plan probable = M1 ∪ M2 ; fond certain = bordure hors de
    l'union ; fond probable = le reste. Repli sur un rectangle si le premier plan
    certain est vide. Calcul sur une image réduite, puis masque agrandi au plus
    proche voisin.
    """
    height, width = rgb.shape[:2]
    scale = min(1.0, params.grabcut_max_side / max(height, width))
    small_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if scale < 1.0:
        img = cv2.resize(rgb, small_size, interpolation=cv2.INTER_AREA)
        m1_s = cv2.resize(m1.astype(np.uint8), small_size, interpolation=cv2.INTER_NEAREST) > 0
        m2_s = cv2.resize(m2.astype(np.uint8), small_size, interpolation=cv2.INTER_NEAREST) > 0
    else:
        img, m1_s, m2_s = rgb, m1, m2
    img = np.ascontiguousarray(img)
    shape_s = img.shape[:2]

    union = m1_s | m2_s
    agreement = m1_s & m2_s
    radius = round(params.sure_fg_erosion_ratio * float(np.hypot(*shape_s)))
    sure_fg = erode_mask(largest_component(agreement), radius)

    roi_s: tuple[int, int, int, int] | None = None
    inside_roi = np.ones(shape_s, dtype=bool)
    if params.roi is not None:
        x, y, w, h = params.roi
        roi_s = (round(x * scale), round(y * scale), max(1, round(w * scale)),
                 max(1, round(h * scale)))
        inside_roi = roi_mask(shape_s, roi_s)
        union &= inside_roi
        sure_fg &= inside_roi

    # Membre plein cadre : la bordure est elle-même de la peau, GrabCut n'a pas
    # d'échantillon de fond fiable (le repli sur un rectangle opposerait peau et peau).
    if union.sum() >= FULL_FRAME_COVERAGE * inside_roi.sum():
        return _upscale(union, (width, height), scale), FULL_FRAME_FALLBACK

    gc_mask = np.full(shape_s, cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[union] = cv2.GC_PR_FGD
    gc_mask[border_band(shape_s, params.border_ratio) & ~union] = cv2.GC_BGD
    gc_mask[~inside_roi] = cv2.GC_BGD
    gc_mask[sure_fg] = cv2.GC_FGD

    fallback: str | None = None
    rect = (0, 0, 1, 1)
    mode = cv2.GC_INIT_WITH_MASK
    if not sure_fg.any():
        mode = cv2.GC_INIT_WITH_RECT
        if roi_s is not None:
            rect = roi_s
            fallback = "rectangle d'intérêt fourni"
        else:
            mx = round(params.rect_margin_ratio * shape_s[1])
            my = round(params.rect_margin_ratio * shape_s[0])
            rect = (mx, my, max(1, shape_s[1] - 2 * mx), max(1, shape_s[0] - 2 * my))
            fallback = "rectangle centré (marge de 5 %)"
        gc_mask = np.zeros(shape_s, dtype=np.uint8)
    else:
        has_background = bool(np.isin(gc_mask, (cv2.GC_BGD, cv2.GC_PR_BGD)).any())
        if not has_background:
            # Le membre couvre tout le cadre : GrabCut n'a pas d'échantillon de fond.
            return _upscale(union, (width, height), scale), FULL_FRAME_FALLBACK

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    cv2.setRNGSeed(seed)
    try:
        cv2.grabCut(img, gc_mask, rect, bgd_model, fgd_model, params.grabcut_iter, mode)
        result_s = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
    except cv2.error:
        result_s = union
        fallback = "union M1 ∪ M2 (échec de GrabCut)"
    return _upscale(result_s, (width, height), scale), fallback


def _upscale(mask: np.ndarray, size: tuple[int, int], scale: float) -> np.ndarray:
    if scale >= 1.0:
        return mask
    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
def segment_body(
    rgb: np.ndarray,
    params: BodySegmentationParams | None = None,
    thresholds: BodyQualityThresholds | None = None,
    seed: int = config.RANDOM_SEED,
) -> BodySegmentationResult:
    """Segmente le membre avec la méthode choisie et évalue la qualité du résultat.

    M1 et M2 sont toujours calculés : ils servent à M3 et au contrôle qualité
    (accord entre méthodes).
    """
    params = params or BodySegmentationParams()
    thresholds = thresholds or BodyQualityThresholds()
    lab = rgb_to_lab(rgb)
    m1 = skin_mask_ycrcb(rgb, params)
    m2, distance_map, threshold = background_model(lab, params, skin_hint=m1, seed=seed)

    fallback: str | None = None
    if params.method == BodyMethod.M1_SKIN_YCRCB:
        raw = m1.copy()
    elif params.method == BodyMethod.M2_BACKGROUND_MODEL:
        raw = m2.copy()
    elif params.method == BodyMethod.M3_GRABCUT_HYBRID:
        raw, fallback = grabcut_hybrid(rgb, m1, m2, params, seed=seed)
    else:  # pragma: no cover - garanti par l'énumération
        raise BodySegmentationError(f"Méthode de segmentation inconnue : {params.method}.")
    if params.roi is not None and params.method != BodyMethod.M3_GRABCUT_HYBRID:
        raw &= roi_mask(raw.shape, params.roi)

    min_area = thresholds.significant_component_ratio * raw.size
    n_significant = int((component_areas(raw) >= min_area).sum())
    mask = refine_body_mask(raw, params.refine)
    solidity_value = solidity(mask)
    iou = mask_iou(m1, m2)
    issues = body_quality_issues(
        area_ratio=float(mask.mean()),
        n_significant_components=n_significant,
        solidity_value=solidity_value,
        iou_m1_m2=iou,
        fallback=fallback,
        thresholds=thresholds,
    )
    return BodySegmentationResult(
        method=params.method,
        mask=mask,
        raw_mask=raw,
        m1=m1,
        m2=m2,
        background_distance=distance_map,
        background_threshold=threshold,
        n_significant_components=n_significant,
        solidity=solidity_value,
        iou_m1_m2=iou,
        fallback=fallback,
        issues=tuple(issues),
        status=status_from_issues(issues),
    )

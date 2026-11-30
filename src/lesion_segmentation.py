"""Segmentation de la zone cutanée candidate — document 06 §4.

Quatre méthodes, toutes restreintes au membre M :

- **A** : seuillage HSV fixe — référence de base, transparente, et *témoin* de la
  dépendance aux seuils absolus (la plus sensible au phototype attendue) ;
- **B** : Lab, en mode adaptatif (z(a*) ≥ k_a par rapport à la peau du sujet,
  option « squames ») ou absolu (a* ≥ a_min) ;
- **C** (défaut) : score combiné érythème + squames + texture, seuil
  τ = max(Otsu, τ_min) ; τ_min sert de garde-fou contre les images sans lésion ;
- **D** : K-means sur (z_L, z_a, z_b), clusters retenus selon leur écart moyen à
  la peau de référence.

Il s'agit de **zones visuellement candidates** selon des critères colorimétriques
et texturaux, et non d'une identification médicale.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np
from skimage.filters import threshold_otsu

import config
from src.color_spaces import chroma, hue_in_range, rgb_to_hsv, rgb_to_lab
from src.exceptions import LesionSegmentationError
from src.features import (
    ReferenceSkin,
    estimate_reference_skin,
    local_std,
    robust_stats,
    specular_mask,
)
from src.mask_refinement import RemovedComponent, refine_lesion_mask
from src.models import (
    CombinedParams,
    HsvParams,
    KMeansParams,
    LabMode,
    LabParams,
    LesionMethod,
    LesionQualityThresholds,
    LesionSegmentationParams,
    QualityIssue,
    QualityStatus,
)
from src.quality_control import lesion_quality_issues, status_from_issues

METHOD_LABELS_FR = {
    LesionMethod.A_HSV_FIXED: "A — seuillage HSV fixe",
    LesionMethod.B_LAB: "B — Lab (adaptatif ou absolu)",
    LesionMethod.C_COMBINED: "C — score combiné (érythème, squames, texture)",
    LesionMethod.D_KMEANS: "D — K-means dans Lab normalisé",
}


@dataclass(frozen=True)
class ClusterInfo:
    """Description d'un cluster de la méthode D."""

    index: int
    n_pixels: int
    mean_z_l: float
    mean_z_a: float
    mean_z_b: float
    mean_chroma: float
    is_candidate: bool


@dataclass(frozen=True)
class ColorContext:
    """Représentations colorimétriques et peau de référence partagées par les méthodes."""

    lab: np.ndarray
    hsv: np.ndarray
    chroma: np.ndarray
    specular: np.ndarray
    reference: ReferenceSkin


@dataclass(frozen=True)
class RawSegmentation:
    """Sortie brute d'une méthode, avant raffinement."""

    mask: np.ndarray
    score_map: np.ndarray | None = None
    score_label: str | None = None
    maps: dict[str, np.ndarray] = field(default_factory=dict)
    threshold: float | None = None
    separability: float | None = None
    clusters: tuple[ClusterInfo, ...] = ()


@dataclass(frozen=True)
class LesionSegmentationResult:
    """Résultat de la segmentation de la zone (masques à la résolution de travail)."""

    method: LesionMethod
    mask: np.ndarray
    raw_mask: np.ndarray
    score_map: np.ndarray | None
    score_label: str | None
    maps: dict[str, np.ndarray]
    threshold: float | None
    separability: float | None
    clusters: tuple[ClusterInfo, ...]
    reference: ReferenceSkin
    specular: np.ndarray
    removed: tuple[RemovedComponent, ...]
    removed_mask: np.ndarray
    n_components: int
    issues: tuple[QualityIssue, ...]
    status: QualityStatus


# ---------------------------------------------------------------------------
# Contexte commun
# ---------------------------------------------------------------------------
def build_color_context(
    rgb: np.ndarray, body_mask: np.ndarray, params: LesionSegmentationParams
) -> ColorContext:
    """Calcule Lab, HSV, chroma, reflets et peau de référence une seule fois."""
    lab = rgb_to_lab(rgb)
    hsv = rgb_to_hsv(rgb)
    specular = specular_mask(hsv, lab, params.reference)
    reference = estimate_reference_skin(lab, body_mask, specular, params.reference)
    return ColorContext(lab=lab, hsv=hsv, chroma=chroma(lab), specular=specular,
                        reference=reference)


def otsu_with_separability(values: np.ndarray) -> tuple[float, float]:
    """Seuil d'Otsu et séparabilité η = σ²_inter / σ²_totale de la partition obtenue."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    if flat.size == 0:
        return 0.0, 0.0
    total_var = float(flat.var())
    if total_var <= 1e-12:
        return float(flat.max()), 0.0
    threshold = float(threshold_otsu(flat))
    high = flat > threshold
    w1 = float(high.mean())
    w0 = 1.0 - w1
    if w0 == 0.0 or w1 == 0.0:
        return threshold, 0.0
    between = w0 * w1 * (float(flat[~high].mean()) - float(flat[high].mean())) ** 2
    return threshold, float(between / total_var)


# ---------------------------------------------------------------------------
# Méthodes
# ---------------------------------------------------------------------------
def method_a_hsv(ctx: ColorContext, body: np.ndarray, params: HsvParams) -> RawSegmentation:
    """A — seuillage HSV fixe (plage de teinte circulaire)."""
    h, s, v = ctx.hsv[..., 0], ctx.hsv[..., 1], ctx.hsv[..., 2]
    mask = (
        hue_in_range(h, params.hue_start_deg, params.hue_end_deg)
        & (s >= params.s_min) & (s <= params.s_max)
        & (v >= params.v_min) & (v <= params.v_max)
        & body
    )
    return RawSegmentation(mask=mask)


def method_b_lab(ctx: ColorContext, body: np.ndarray, params: LabParams) -> RawSegmentation:
    """B — Lab adaptatif (z-scores relatifs à la peau du sujet) ou absolu."""
    lab = ctx.lab
    domain = body & ~ctx.specular
    if params.mode == LabMode.ABSOLUTE:
        mask = (lab[..., 1] >= params.a_min) & (lab[..., 0] >= params.l_min) & (
            lab[..., 0] <= params.l_max
        )
        return RawSegmentation(mask=mask & domain, score_map=lab[..., 1].copy(),
                               score_label="a*", threshold=params.a_min)
    ref = ctx.reference
    z_a = ref.a_star.z(lab[..., 1])
    mask = z_a >= params.k_a
    if params.include_scales:
        z_l = ref.l_star.z(lab[..., 0])
        mask |= (z_l >= params.k_l) & (ctx.chroma <= ref.chroma.median)
    return RawSegmentation(mask=mask & domain, score_map=z_a, score_label="z(a*)",
                           threshold=params.k_a)


def method_c_combined(
    ctx: ColorContext, body: np.ndarray, params: CombinedParams
) -> RawSegmentation:
    """C — score combiné S = (w_e·e + w_s·s + w_t·t) / Σw, seuil τ = max(Otsu, τ_min)."""
    ref = ctx.reference
    lab = ctx.lab
    z_max = np.float32(params.z_max)
    erythema = np.clip(ref.a_star.z(lab[..., 1]), 0.0, z_max)
    paler = ctx.chroma <= ref.chroma.median
    scale = np.where(paler, np.clip(ref.l_star.z(lab[..., 0]), 0.0, z_max), 0.0).astype(np.float32)
    texture_raw = local_std(lab[..., 0], params.texture_window)
    texture_ref = robust_stats(texture_raw[ref.domain], min_sigma=0.1)
    texture = np.clip(texture_ref.z(texture_raw), 0.0, z_max)
    for component in (erythema, scale, texture):
        component[ctx.specular] = 0.0

    weights = params.w_erythema + params.w_scale + params.w_texture
    score = (
        params.w_erythema * erythema + params.w_scale * scale + params.w_texture * texture
    ) / weights
    if params.smoothing_sigma > 0:
        score = cv2.GaussianBlur(score.astype(np.float32), (0, 0), params.smoothing_sigma)
    score = score.astype(np.float32)

    domain = body & ~ctx.specular
    otsu, eta = otsu_with_separability(score[domain])
    tau = max(otsu, params.tau_min)
    mask = (score > tau) & domain
    return RawSegmentation(
        mask=mask,
        score_map=score,
        score_label="score combiné S",
        maps={"érythème": erythema, "squames": scale, "texture": texture},
        threshold=float(tau),
        separability=eta,
    )


def method_d_kmeans(
    ctx: ColorContext,
    body: np.ndarray,
    params: KMeansParams,
    seed: int = config.RANDOM_SEED,
) -> RawSegmentation:
    """D — K-means sur (z_L, z_a, z_b) ; clusters candidats selon leur écart moyen."""
    ref = ctx.reference
    lab = ctx.lab
    domain = body & ~ctx.specular
    n_pixels = int(domain.sum())
    empty = np.zeros_like(body, dtype=bool)
    if n_pixels < params.k:
        return RawSegmentation(mask=empty)

    features = np.stack(
        [ref.l_star.z(lab[..., 0])[domain], ref.a_star.z(lab[..., 1])[domain],
         ref.b_star.z(lab[..., 2])[domain]],
        axis=1,
    ).astype(np.float32)
    fit = features
    if n_pixels > params.max_fit_pixels:
        rng = np.random.default_rng(seed)
        fit = features[rng.choice(n_pixels, params.max_fit_pixels, replace=False)]
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-3)
    _, _, centers = cv2.kmeans(fit, params.k, None, criteria, params.attempts,
                               cv2.KMEANS_PP_CENTERS)

    assignment = np.empty(n_pixels, dtype=np.int32)
    chunk = 250_000
    for start in range(0, n_pixels, chunk):
        part = features[start : start + chunk]
        d2 = ((part[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        assignment[start : start + chunk] = d2.argmin(axis=1)

    chroma_values = ctx.chroma[domain]
    clusters: list[ClusterInfo] = []
    candidates: list[int] = []
    for index in range(params.k):
        members = assignment == index
        count = int(members.sum())
        if count == 0:
            continue
        mean_z = features[members].mean(axis=0)
        mean_c = float(chroma_values[members].mean())
        is_candidate = bool(
            mean_z[1] >= params.k_a or (mean_z[0] >= params.k_l and mean_c < ref.chroma.median)
        )
        if is_candidate:
            candidates.append(index)
        clusters.append(ClusterInfo(index=index, n_pixels=count, mean_z_l=float(mean_z[0]),
                                    mean_z_a=float(mean_z[1]), mean_z_b=float(mean_z[2]),
                                    mean_chroma=mean_c, is_candidate=is_candidate))

    mask = empty.copy()
    mask[domain] = np.isin(assignment, candidates)
    label_map = np.full(body.shape, -1.0, dtype=np.float32)
    label_map[domain] = assignment.astype(np.float32)
    return RawSegmentation(mask=mask, score_map=label_map, score_label="cluster K-means",
                           clusters=tuple(clusters))


def k_a_for(params: LesionSegmentationParams) -> float:
    """Seuil d'érythème utilisé par les filtres d'ombre et de bord."""
    if params.method == LesionMethod.D_KMEANS:
        return params.kmeans.k_a
    return params.lab.k_a


def run_method(
    ctx: ColorContext,
    body: np.ndarray,
    params: LesionSegmentationParams,
    seed: int = config.RANDOM_SEED,
) -> RawSegmentation:
    """Exécute la méthode demandée (registre des méthodes)."""
    registry: dict[LesionMethod, Callable[[], RawSegmentation]] = {
        LesionMethod.A_HSV_FIXED: lambda: method_a_hsv(ctx, body, params.hsv),
        LesionMethod.B_LAB: lambda: method_b_lab(ctx, body, params.lab),
        LesionMethod.C_COMBINED: lambda: method_c_combined(ctx, body, params.combined),
        LesionMethod.D_KMEANS: lambda: method_d_kmeans(ctx, body, params.kmeans, seed),
    }
    if params.method not in registry:  # pragma: no cover - garanti par l'énumération
        raise LesionSegmentationError(f"Méthode de segmentation inconnue : {params.method}.")
    return registry[params.method]()


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
def segment_lesion(
    rgb: np.ndarray,
    body_mask: np.ndarray,
    params: LesionSegmentationParams | None = None,
    thresholds: LesionQualityThresholds | None = None,
    seed: int = config.RANDOM_SEED,
    context: ColorContext | None = None,
) -> LesionSegmentationResult:
    """Segmente la zone candidate dans le membre, raffine le masque et évalue sa qualité.

    ``context`` permet de réutiliser la peau de référence entre plusieurs méthodes
    (comparaison B/C) sans la recalculer.
    """
    params = params or LesionSegmentationParams()
    thresholds = thresholds or LesionQualityThresholds()
    if body_mask.shape != rgb.shape[:2]:
        raise LesionSegmentationError("Le masque du membre n'a pas les dimensions de l'image.")
    body = body_mask.astype(bool)
    ctx = context or build_color_context(rgb, body, params)
    raw = run_method(ctx, body, params, seed)
    refined = refine_lesion_mask(
        raw.mask, body, ctx.lab, ctx.specular, ctx.reference, params.refine, k_a_for(params)
    )
    issues = lesion_quality_issues(
        n_components=refined.n_components,
        separability=raw.separability,
        separability_min=params.combined.separability_min,
        reference_fallback=ctx.reference.fallback,
        thresholds=thresholds,
    )
    return LesionSegmentationResult(
        method=params.method,
        mask=refined.mask,
        raw_mask=raw.mask,
        score_map=raw.score_map,
        score_label=raw.score_label,
        maps=raw.maps,
        threshold=raw.threshold,
        separability=raw.separability,
        clusters=raw.clusters,
        reference=ctx.reference,
        specular=ctx.specular,
        removed=refined.removed,
        removed_mask=refined.removed_mask,
        n_components=refined.n_components,
        issues=tuple(issues),
        status=status_from_issues(issues),
    )

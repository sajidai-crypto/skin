"""Raffinement des masques : morphologie, composantes connexes, filtres de faux positifs.

Le filtrage par taille utilise ``cv2.connectedComponentsWithStats`` (API stable),
et non ``skimage.morphology.remove_small_objects`` dont le paramètre
``min_size`` est déprécié depuis scikit-image 0.26.

Conventions de connexité : premier plan en 8-connexité, fond (trous) en
4-connexité, ce qui est la paire topologiquement cohérente.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.features import ReferenceSkin
from src.models import BodyRefinementParams, LesionRefinementParams


# ---------------------------------------------------------------------------
# Primitives
# ---------------------------------------------------------------------------
def ellipse_kernel(size_px: int) -> np.ndarray:
    """Élément structurant elliptique de taille ``size_px`` (rendue impaire)."""
    size = max(1, int(size_px))
    if size % 2 == 0:
        size += 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def morph_open(mask: np.ndarray, size_px: int) -> np.ndarray:
    """Ouverture morphologique (supprime les détails plus petits que l'élément)."""
    if size_px <= 1:
        return mask.copy()
    out = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, ellipse_kernel(size_px))
    return out.astype(bool)


def morph_close(mask: np.ndarray, size_px: int) -> np.ndarray:
    """Fermeture morphologique (comble les petites brèches)."""
    if size_px <= 1:
        return mask.copy()
    out = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, ellipse_kernel(size_px))
    return out.astype(bool)


def connected_components(
    mask: np.ndarray, connectivity: int = 8
) -> tuple[int, np.ndarray, np.ndarray]:
    """Étiquetage : (nombre d'étiquettes fond compris, carte d'étiquettes, statistiques)."""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=connectivity
    )
    return n_labels, labels, stats


def component_areas(mask: np.ndarray) -> np.ndarray:
    """Aires (pixels) des composantes du premier plan."""
    n_labels, _, stats = connected_components(mask)
    return stats[1:n_labels, cv2.CC_STAT_AREA].astype(np.int64)


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Plus grande composante connexe (masque vide si le masque est vide)."""
    n_labels, labels, stats = connected_components(mask)
    if n_labels <= 1:
        return np.zeros_like(mask, dtype=bool)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best


def keep_components_min_ratio(mask: np.ndarray, min_ratio: float) -> np.ndarray:
    """Conserve les composantes dont l'aire est ≥ ``min_ratio`` × aire de la plus grande."""
    n_labels, labels, stats = connected_components(mask)
    if n_labels <= 1:
        return np.zeros_like(mask, dtype=bool)
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
    keep = areas >= min_ratio * areas[1:].max()
    keep[0] = False
    return keep[labels]


def remove_small_components(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Supprime les composantes de moins de ``min_px`` pixels."""
    if min_px <= 1:
        return mask.copy()
    n_labels, labels, stats = connected_components(mask)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[labels] if n_labels > 1 else np.zeros_like(mask, dtype=bool)


def fill_holes(mask: np.ndarray, max_hole_px: int | None = None) -> np.ndarray:
    """Remplit les trous (composantes du fond ne touchant pas le bord de l'image).

    Si ``max_hole_px`` est donné, seuls les trous d'aire ≤ ``max_hole_px`` sont remplis.
    """
    n_labels, labels, stats = connected_components(~mask, connectivity=4)
    if n_labels <= 1:
        return mask.copy()
    is_hole = np.ones(n_labels, dtype=bool)
    is_hole[0] = False  # étiquette 0 = premier plan de ``mask``
    touching = np.unique(
        np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    )
    is_hole[touching] = False
    if max_hole_px is not None:
        is_hole &= stats[:, cv2.CC_STAT_AREA] <= max_hole_px
    return mask | is_hole[labels]


def median_smooth(mask: np.ndarray, ksize: int) -> np.ndarray:
    """Lissage du contour par filtre médian sur le masque binaire."""
    if ksize <= 1:
        return mask.copy()
    return cv2.medianBlur(mask.astype(np.uint8) * 255, ksize) > 127


def solidity(mask: np.ndarray) -> float:
    """Solidité = aire / aire de l'enveloppe convexe de l'ensemble du masque (0 si vide)."""
    area = int(mask.sum())
    if area == 0:
        return 0.0
    points = cv2.findNonZero(mask.astype(np.uint8))
    hull = cv2.convexHull(points)
    hull_mask = np.zeros(mask.shape, dtype=np.uint8)
    cv2.fillConvexPoly(hull_mask, hull, 1)
    hull_area = int(hull_mask.sum())
    return float(min(1.0, area / hull_area)) if hull_area > 0 else 0.0


# ---------------------------------------------------------------------------
# Membre
# ---------------------------------------------------------------------------
def refine_body_mask(mask: np.ndarray, params: BodyRefinementParams | None = None) -> np.ndarray:
    """Post-traitement du membre (document 06 §3.4).

    Fermeture → ouverture → région principale → remplissage des trous → lissage
    médian → région principale et remplissage à nouveau (le lissage peut rouvrir
    un trou ou détacher un fragment). Le remplissage des trous est indispensable :
    il réintègre dans le dénominateur les plaques et squames que M1 ou M2 auraient
    exclues.
    """
    params = params or BodyRefinementParams()

    def select(m: np.ndarray) -> np.ndarray:
        if params.keep_multi_regions:
            return keep_components_min_ratio(m, params.multi_region_min_ratio)
        return largest_component(m)

    out = morph_close(mask, params.close_px)
    out = morph_open(out, params.open_px)
    out = select(out)
    if params.fill_holes:
        out = fill_holes(out)
    if params.median_ksize > 1 and out.any():
        out = select(median_smooth(out, params.median_ksize))
        if params.fill_holes:
            out = fill_holes(out)
    return out


# ---------------------------------------------------------------------------
# Zone candidate
# ---------------------------------------------------------------------------
REMOVAL_REASONS_FR = {
    "taille": "composante trop petite",
    "ombre": "zone sombre sans rougeur (ombre probable)",
    "reflet": "reflet spéculaire probable",
    "filiforme": "structure filiforme (pli, poil, bord)",
    "bord": "bande au bord du membre sans rougeur",
}


@dataclass(frozen=True)
class RemovedComponent:
    """Composante retirée par un filtre, avec son motif (affichage EF-26)."""

    reason: str                                  # clé de REMOVAL_REASONS_FR
    area_px: int
    bbox: tuple[int, int, int, int] | None       # (x, y, largeur, hauteur)
    count: int = 1                               # > 1 pour l'entrée agrégée « taille »

    @property
    def reason_fr(self) -> str:
        return REMOVAL_REASONS_FR.get(self.reason, self.reason)


@dataclass(frozen=True)
class LesionRefinementResult:
    mask: np.ndarray
    removed: tuple[RemovedComponent, ...]
    removed_mask: np.ndarray
    n_components: int


def _shape_descriptors(component: np.ndarray) -> tuple[float, float]:
    """Excentricité et longueur du petit axe de l'ellipse de mêmes moments d'inertie."""
    ys, xs = np.nonzero(component)
    if xs.size < 2:
        return 0.0, 0.0
    cov = np.cov(np.vstack([xs, ys]).astype(np.float64), bias=True)
    eigvals = np.sort(np.linalg.eigvalsh(cov))
    lam_minor, lam_major = max(float(eigvals[0]), 0.0), max(float(eigvals[1]), 0.0)
    if lam_major <= 0.0:
        return 0.0, 0.0
    eccentricity = float(np.sqrt(max(0.0, 1.0 - lam_minor / lam_major)))
    return eccentricity, 4.0 * float(np.sqrt(lam_minor))


def refine_lesion_mask(
    mask: np.ndarray,
    body_mask: np.ndarray,
    lab: np.ndarray,
    specular: np.ndarray,
    reference: ReferenceSkin,
    params: LesionRefinementParams,
    k_a: float,
) -> LesionRefinementResult:
    """Post-traitement de la zone candidate (document 06 §4.6).

    Restriction au membre → ouverture → fermeture → remplissage des petits trous →
    taille minimale → filtres ombre, reflet, filiforme et bord (dans cet ordre ; une
    composante retirée l'est pour le premier motif rencontré).
    """
    out = mask & body_mask
    out = morph_open(out, params.open_px)
    out = morph_close(out, params.close_px)
    if params.fill_holes_max_px > 0:
        out = fill_holes(out, params.fill_holes_max_px)
    out &= body_mask

    removed: list[RemovedComponent] = []
    removed_mask = np.zeros_like(out, dtype=bool)

    n_labels, labels, stats = connected_components(out)
    areas = stats[:, cv2.CC_STAT_AREA]
    small = areas < params.min_component_px
    small[0] = False
    if small.any():
        small_mask = small[labels]
        removed.append(
            RemovedComponent(
                reason="taille",
                area_px=int(areas[small].sum()),
                bbox=None,
                count=int(small.sum()),
            )
        )
        removed_mask |= small_mask
        out &= ~small_mask

    shadow_l_max = reference.l_star.median - params.shadow_l_sigma * reference.l_star.sigma
    distance_to_edge = (
        cv2.distanceTransform(body_mask.astype(np.uint8), cv2.DIST_L2, 5)
        if params.border_filter
        else None
    )
    for label in range(1, n_labels):
        if small[label]:
            continue
        x, y, w, h, area = (int(v) for v in stats[label])
        component = labels[y : y + h, x : x + w] == label
        mean_l = float(lab[y : y + h, x : x + w, 0][component].mean())
        mean_a = float(lab[y : y + h, x : x + w, 1][component].mean())
        mean_z_a = (mean_a - reference.a_star.median) / reference.a_star.sigma
        not_red = mean_z_a < k_a

        reason: str | None = None
        if params.shadow_filter and mean_l < shadow_l_max and not_red:
            reason = "ombre"
        elif (
            params.specular_filter
            and float(specular[y : y + h, x : x + w][component].mean())
            > params.specular_fraction_max
        ):
            reason = "reflet"
        elif params.filiform_filter:
            eccentricity, minor_axis = _shape_descriptors(component)
            if (
                eccentricity > params.filiform_eccentricity
                and minor_axis < params.filiform_minor_axis_px
            ):
                reason = "filiforme"
        if (
            reason is None
            and distance_to_edge is not None
            and float(distance_to_edge[y : y + h, x : x + w][component].max())
            < params.border_band_px
            and not_red
        ):
            reason = "bord"

        if reason is not None:
            removed.append(RemovedComponent(reason=reason, area_px=area, bbox=(x, y, w, h)))
            sub = removed_mask[y : y + h, x : x + w]
            sub |= component
            out[y : y + h, x : x + w] &= ~component

    n_final = max(0, connected_components(out)[0] - 1)
    return LesionRefinementResult(
        mask=out, removed=tuple(removed), removed_mask=removed_mask, n_components=n_final
    )

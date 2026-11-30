"""Statistiques robustes, peau de référence, texture locale et opérations morphologiques.

La **peau de référence** (document 06 §4.1) est la base des méthodes B, C et D :
chaque pixel est décrit par son écart robuste z = (X − médiane) / σ̂ à la peau
du sujet lui-même, avec σ̂ = 1,4826 · MAD. Ce choix réduit la dépendance aux
seuils absolus (phototype, éclairage) sans la supprimer.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.color_spaces import chroma, ita_degrees
from src.exceptions import LesionSegmentationError
from src.models import ReferenceSkinParams

SIGMA_FROM_MAD = 1.4826
MIN_REFERENCE_PIXELS = 50


# ---------------------------------------------------------------------------
# Statistiques robustes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RobustStats:
    """Médiane et écart-type robuste (σ̂ = 1,4826 · MAD, avec plancher numérique)."""

    median: float
    sigma: float
    n: int

    def z(self, values: np.ndarray) -> np.ndarray:
        """Écart robuste (values − médiane) / σ̂, en ``float32``."""
        return ((values - np.float32(self.median)) / np.float32(self.sigma)).astype(np.float32)


def robust_stats(values: np.ndarray, min_sigma: float) -> RobustStats:
    """Médiane et σ̂ robustes d'un ensemble de valeurs finies."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    flat = flat[np.isfinite(flat)]
    if flat.size == 0:
        raise ValueError("Aucune valeur pour estimer des statistiques robustes.")
    median = float(np.median(flat))
    mad = float(np.median(np.abs(flat - median)))
    return RobustStats(median=median, sigma=max(SIGMA_FROM_MAD * mad, min_sigma), n=int(flat.size))


# ---------------------------------------------------------------------------
# Morphologie élémentaire sur masques booléens
# ---------------------------------------------------------------------------
def disk_kernel(radius_px: int) -> np.ndarray:
    """Élément structurant elliptique de diamètre 2·r + 1."""
    size = 2 * int(radius_px) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def erode_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Érosion par un disque de rayon ``radius_px`` (le bord de l'image n'érode pas)."""
    if radius_px <= 0:
        return mask.copy()
    return cv2.erode(mask.astype(np.uint8), disk_kernel(radius_px)).astype(bool)


def dilate_mask(mask: np.ndarray, radius_px: int) -> np.ndarray:
    """Dilatation par un disque de rayon ``radius_px``."""
    if radius_px <= 0:
        return mask.copy()
    return cv2.dilate(mask.astype(np.uint8), disk_kernel(radius_px)).astype(bool)


# ---------------------------------------------------------------------------
# Texture locale
# ---------------------------------------------------------------------------
def local_std(channel: np.ndarray, window: int) -> np.ndarray:
    """Écart-type local dans une fenêtre carrée ``window × window`` (``float32``).

    Calcul par moyennes glissantes : √(E[x²] − E[x]²), borné à 0 pour absorber
    les erreurs d'arrondi.
    """
    x = channel.astype(np.float32)
    ksize = (int(window), int(window))
    mean = cv2.blur(x, ksize, borderType=cv2.BORDER_REFLECT)
    mean_sq = cv2.blur(x * x, ksize, borderType=cv2.BORDER_REFLECT)
    return np.sqrt(np.maximum(mean_sq - mean * mean, 0.0)).astype(np.float32)


# ---------------------------------------------------------------------------
# Reflets spéculaires
# ---------------------------------------------------------------------------
def specular_mask(hsv: np.ndarray, lab: np.ndarray, params: ReferenceSkinParams) -> np.ndarray:
    """Pixels probablement spéculaires : très clairs, peu saturés, localement homogènes."""
    bright = hsv[..., 2] > params.specular_v_min
    unsaturated = hsv[..., 1] < params.specular_s_max
    flat = local_std(lab[..., 0], params.specular_window) < params.specular_local_std_max
    return bright & unsaturated & flat


# ---------------------------------------------------------------------------
# Peau de référence
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ReferenceSkin:
    """Statistiques robustes de la peau de référence du sujet.

    ``domain`` est l'ensemble des pixels effectivement utilisés (Ω après les
    exclusions). ``fallback`` indique que l'érosion a vidé Ω et que le membre
    entier a été utilisé (signalé par le contrôle qualité).
    """

    domain: np.ndarray
    l_star: RobustStats
    a_star: RobustStats
    b_star: RobustStats
    chroma: RobustStats
    n_pixels: int
    fallback: bool
    ita_deg: float


def estimate_reference_skin(
    lab: np.ndarray,
    body_mask: np.ndarray,
    specular: np.ndarray,
    params: ReferenceSkinParams,
) -> ReferenceSkin:
    """Estime la peau de référence en deux passes robustes (document 06 §4.1).

    1. Ω = érosion du membre (rayon ``erosion_px``), privé des reflets spéculaires ;
    2. passe 1 : médiane et σ̂ de a* et L* sur Ω ;
    3. passe 2 : exclusion des pixels probablement lésionnels (z_a ou z_L > seuil),
       puis nouvelle estimation sur les pixels restants.
    """
    if not body_mask.any():
        raise LesionSegmentationError(
            "Le masque du membre est vide : la peau de référence ne peut pas être estimée."
        )
    fallback = False
    omega = erode_mask(body_mask, params.erosion_px) & ~specular
    if int(omega.sum()) < MIN_REFERENCE_PIXELS:
        fallback = True
        omega = body_mask & ~specular
        if int(omega.sum()) < MIN_REFERENCE_PIXELS:
            omega = body_mask.copy()

    l_chan = lab[..., 0]
    a_chan = lab[..., 1]
    l_first = robust_stats(l_chan[omega], params.min_sigma)
    a_first = robust_stats(a_chan[omega], params.min_sigma)
    probable_lesion = (a_first.z(a_chan) > params.exclusion_z) | (
        l_first.z(l_chan) > params.exclusion_z
    )
    kept = omega & ~probable_lesion
    domain = kept if int(kept.sum()) >= MIN_REFERENCE_PIXELS else omega

    c_chan = chroma(lab)
    l_stats = robust_stats(l_chan[domain], params.min_sigma)
    b_stats = robust_stats(lab[..., 2][domain], params.min_sigma)
    return ReferenceSkin(
        domain=domain,
        l_star=l_stats,
        a_star=robust_stats(a_chan[domain], params.min_sigma),
        b_star=b_stats,
        chroma=robust_stats(c_chan[domain], params.min_sigma),
        n_pixels=int(domain.sum()),
        fallback=fallback,
        ita_deg=ita_degrees(l_stats.median, b_stats.median),
    )

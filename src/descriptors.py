"""Descripteurs traditionnels pour la classification — amendement 07 §5 et §10.4.

Familles (préfixe du nom de descripteur) :

- ``color`` : statistiques Lab et HSV (moyenne, écart-type, quantiles ; teinte
  traitée comme variable circulaire) ;
- ``lbp`` : histogrammes de motifs binaires locaux uniformes (Ojala et al., 2002) ;
- ``glcm`` : propriétés de Haralick de la matrice de cooccurrence (Haralick et al., 1973) ;
- ``gabor`` : énergie d'un banc de filtres de Gabor ;
- ``shape`` : morphologie de la zone candidate (étendue, fragmentation, forme) ;
- ``relative`` : contraste de la zone candidate par rapport à la peau de référence
  du sujet (z-scores robustes, ΔE₇₆). Cette famille relie la segmentation (T1) à
  la classification (T3).

Régions : ``skin`` (membre ou région de peau M) et ``lesion`` (zone candidate L).
Une région trop petite donne des descripteurs ``NaN`` (à imputer dans le modèle) ;
l'indicateur ``lesion_detected`` le signale.

Le nom complet d'un descripteur est ``{région}_{famille}_{nom}`` (sauf la famille
``relative`` et l'indicateur, propres à la zone) : l'ablation par famille s'en
déduit directement.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

from src.color_spaces import chroma
from src.features import ReferenceSkin
from src.mask_refinement import component_areas, largest_component, solidity
from src.models import DescriptorParams

FAMILIES = ("color", "lbp", "glcm", "gabor", "shape", "relative")
_GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")
_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)


def lightness_u8(lab: np.ndarray) -> np.ndarray:
    """L* ∈ [0, 100] → niveaux de gris 8 bits (base des descripteurs de texture)."""
    return np.clip(np.rint(lab[..., 0] * 2.55), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Couleur
# ---------------------------------------------------------------------------
def color_features(lab: np.ndarray, hsv: np.ndarray, mask: np.ndarray, prefix: str) -> dict:
    """Statistiques de couleur dans ``mask`` (``NaN`` si la région est vide)."""
    out: dict[str, float] = {}
    channels = {
        "L": lab[..., 0], "a": lab[..., 1], "b": lab[..., 2], "C": chroma(lab),
        "S": hsv[..., 1], "V": hsv[..., 2],
    }
    empty = not mask.any()
    for name, channel in channels.items():
        values = channel[mask].astype(np.float64) if not empty else np.empty(0)
        if values.size:
            p10, p50, p90 = np.percentile(values, (10, 50, 90))
            stats = (values.mean(), values.std(), p10, p50, p90)
        else:
            stats = (math.nan,) * 5
        for stat_name, value in zip(("mean", "std", "p10", "p50", "p90"), stats, strict=True):
            out[f"{prefix}_color_{name}_{stat_name}"] = float(value)
    # Teinte : moyenne circulaire (cos, sin) et longueur résultante (dispersion).
    if not empty:
        theta = np.deg2rad(hsv[..., 0][mask].astype(np.float64))
        cos_m, sin_m = float(np.cos(theta).mean()), float(np.sin(theta).mean())
        out[f"{prefix}_color_H_cos"] = cos_m
        out[f"{prefix}_color_H_sin"] = sin_m
        out[f"{prefix}_color_H_resultant"] = float(np.hypot(cos_m, sin_m))
    else:
        for name in ("H_cos", "H_sin", "H_resultant"):
            out[f"{prefix}_color_{name}"] = math.nan
    return out


# ---------------------------------------------------------------------------
# Texture
# ---------------------------------------------------------------------------
def lbp_features(gray: np.ndarray, mask: np.ndarray, params: DescriptorParams,
                 prefix: str) -> dict:
    """Histogrammes LBP uniformes (P + 2 classes par rayon), normalisés dans ``mask``."""
    out: dict[str, float] = {}
    enough = int(mask.sum()) >= params.min_region_px
    for radius in params.lbp_radii:
        points = params.lbp_points_per_radius * radius
        n_bins = points + 2
        if enough:
            codes = local_binary_pattern(gray, points, radius, method="uniform")
            hist = np.bincount(codes[mask].astype(np.int64), minlength=n_bins)[:n_bins]
            hist = hist / hist.sum()
        else:
            hist = np.full(n_bins, math.nan)
        for index, value in enumerate(hist):
            out[f"{prefix}_lbp_r{radius}_{index:02d}"] = float(value)
    return out


def glcm_features(gray: np.ndarray, mask: np.ndarray, params: DescriptorParams,
                  prefix: str) -> dict:
    """Propriétés de Haralick par distance (moyenne sur 4 orientations), dans ``mask``.

    Les pixels hors région reçoivent le niveau 0, puis la ligne et la colonne 0 de
    la matrice sont retirées : seules les paires de pixels **toutes deux** dans la
    région sont comptées.
    """
    out: dict[str, float] = {}
    levels = params.glcm_levels
    names = [f"{prefix}_glcm_d{d}_{p}" for d in params.glcm_distances for p in _GLCM_PROPS]
    if int(mask.sum()) < params.min_region_px:
        return dict.fromkeys(names, math.nan)
    quantized = (gray.astype(np.int32) * levels) // 256 + 1          # 1 … levels
    quantized[~mask] = 0
    matrix = graycomatrix(quantized.astype(np.uint16), distances=list(params.glcm_distances),
                          angles=list(_ANGLES), levels=levels + 1, symmetric=True,
                          normed=False)[1:, 1:, :, :].astype(np.float64)
    totals = matrix.sum(axis=(0, 1), keepdims=True)
    valid = totals[0, 0] > 0
    matrix = np.divide(matrix, totals, out=np.zeros_like(matrix), where=totals > 0)
    for prop in _GLCM_PROPS:
        with np.errstate(invalid="ignore", divide="ignore"):         # tranches vides filtrées
            values = graycoprops(matrix, prop)                       # (distances, angles)
        for d_index, distance in enumerate(params.glcm_distances):
            row = values[d_index][valid[d_index]]
            out[f"{prefix}_glcm_d{distance}_{prop}"] = float(row.mean()) if row.size else math.nan
    return out


def gabor_bank(params: DescriptorParams) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Banc de Gabor (partie réelle et imaginaire), largeur de bande d'environ 1 octave."""
    bank = []
    for wavelength in params.gabor_wavelengths_px:
        sigma = 0.56 * wavelength
        ksize = int(2 * math.ceil(3 * sigma) + 1)
        for k in range(params.gabor_orientations):
            theta = k * np.pi / params.gabor_orientations
            real = cv2.getGaborKernel((ksize, ksize), sigma, theta, wavelength, 1.0, 0.0,
                                      ktype=cv2.CV_32F)
            imag = cv2.getGaborKernel((ksize, ksize), sigma, theta, wavelength, 1.0,
                                      np.pi / 2, ktype=cv2.CV_32F)
            real -= real.mean()                                       # réponse nulle au continu
            bank.append((f"w{wavelength:g}_o{k}", real, imag))
    return bank


def gabor_magnitudes(gray: np.ndarray, params: DescriptorParams) -> dict[str, np.ndarray]:
    """Cartes d'amplitude de Gabor (calculées une fois, réutilisées par région)."""
    x = gray.astype(np.float32) / 255.0
    maps = {}
    for name, real, imag in gabor_bank(params):
        re = cv2.filter2D(x, cv2.CV_32F, real, borderType=cv2.BORDER_REFLECT)
        im = cv2.filter2D(x, cv2.CV_32F, imag, borderType=cv2.BORDER_REFLECT)
        maps[name] = np.sqrt(re * re + im * im)
    return maps


def gabor_features(magnitudes: dict[str, np.ndarray], mask: np.ndarray,
                   params: DescriptorParams, prefix: str) -> dict:
    """Moyenne et écart-type de l'amplitude de chaque filtre dans ``mask``."""
    out: dict[str, float] = {}
    enough = int(mask.sum()) >= params.min_region_px
    for name, magnitude in magnitudes.items():
        values = magnitude[mask] if enough else None
        out[f"{prefix}_gabor_{name}_mean"] = float(values.mean()) if enough else math.nan
        out[f"{prefix}_gabor_{name}_std"] = float(values.std()) if enough else math.nan
    return out


# ---------------------------------------------------------------------------
# Forme et contraste relatif de la zone candidate
# ---------------------------------------------------------------------------
def shape_features(lesion: np.ndarray, skin: np.ndarray) -> dict:
    """Étendue, fragmentation et forme de la zone candidate (dans la peau)."""
    skin_px = int(skin.sum())
    areas = component_areas(lesion)
    out = {
        "lesion_shape_fraction": float(lesion.sum() / skin_px) if skin_px else math.nan,
        "lesion_shape_n_components": float(areas.size),
        "lesion_shape_largest_fraction": (
            float(areas.max() / areas.sum()) if areas.size else math.nan
        ),
    }
    main = largest_component(lesion)
    if main.any():
        contours, _ = cv2.findContours(main.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_NONE)
        perimeter = sum(cv2.arcLength(c, True) for c in contours)
        area = float(main.sum())
        x, y, w, h = cv2.boundingRect(cv2.findNonZero(main.astype(np.uint8)))
        out["lesion_shape_circularity"] = (
            float(min(1.0, 4 * math.pi * area / perimeter**2)) if perimeter > 0 else math.nan
        )
        out["lesion_shape_solidity"] = solidity(main)
        out["lesion_shape_extent"] = area / float(w * h)
        ys, xs = np.nonzero(main)
        if xs.size >= 2:
            eig = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([xs, ys]), bias=True)))
            out["lesion_shape_eccentricity"] = (
                float(math.sqrt(max(0.0, 1 - eig[0] / eig[1]))) if eig[1] > 0 else 0.0
            )
        else:
            out["lesion_shape_eccentricity"] = 0.0
    else:
        for name in ("circularity", "solidity", "extent", "eccentricity"):
            out[f"lesion_shape_{name}"] = math.nan
    return out


def relative_features(lab: np.ndarray, lesion: np.ndarray, reference: ReferenceSkin | None,
                      params: DescriptorParams) -> dict:
    """Écart de la zone candidate à la peau de référence du sujet (z robustes, ΔE₇₆)."""
    names = ("z_L", "z_a", "z_b", "z_C", "delta_e")
    if reference is None or int(lesion.sum()) < params.min_region_px:
        return {f"lesion_relative_{n}": math.nan for n in names}
    med_l = float(np.median(lab[..., 0][lesion]))
    med_a = float(np.median(lab[..., 1][lesion]))
    med_b = float(np.median(lab[..., 2][lesion]))
    med_c = float(np.median(chroma(lab)[lesion]))
    ref = reference
    delta_e = math.sqrt((med_l - ref.l_star.median) ** 2 + (med_a - ref.a_star.median) ** 2
                        + (med_b - ref.b_star.median) ** 2)
    return {
        "lesion_relative_z_L": (med_l - ref.l_star.median) / ref.l_star.sigma,
        "lesion_relative_z_a": (med_a - ref.a_star.median) / ref.a_star.sigma,
        "lesion_relative_z_b": (med_b - ref.b_star.median) / ref.b_star.sigma,
        "lesion_relative_z_C": (med_c - ref.chroma.median) / ref.chroma.sigma,
        "lesion_relative_delta_e": delta_e,
    }


# ---------------------------------------------------------------------------
# Point d'entrée
# ---------------------------------------------------------------------------
def extract_descriptors(
    lab: np.ndarray,
    hsv: np.ndarray,
    skin_mask: np.ndarray,
    lesion_mask: np.ndarray,
    reference: ReferenceSkin | None,
    params: DescriptorParams | None = None,
) -> dict[str, float]:
    """Vecteur de descripteurs d'une image (ordre des clés stable).

    ``reference`` peut valoir ``None`` (peau de référence indisponible) : les
    descripteurs ``relative`` valent alors ``NaN``.
    """
    params = params or DescriptorParams()
    gray = lightness_u8(lab)
    magnitudes = gabor_magnitudes(gray, params)
    lesion = lesion_mask & skin_mask
    out: dict[str, float] = {"lesion_detected": float(int(lesion.sum()) >= params.min_region_px)}
    for region, mask in (("skin", skin_mask), ("lesion", lesion)):
        out.update(color_features(lab, hsv, mask, region))
        out.update(lbp_features(gray, mask, params, region))
        out.update(glcm_features(gray, mask, params, region))
        out.update(gabor_features(magnitudes, mask, params, region))
    out.update(shape_features(lesion, skin_mask))
    out.update(relative_features(lab, lesion, reference, params))
    return out


def feature_family(name: str) -> str:
    """Famille d'un descripteur d'après son nom (« indicator » pour ``lesion_detected``)."""
    for family in FAMILIES:
        if f"_{family}_" in name:
            return family
    return "indicator"

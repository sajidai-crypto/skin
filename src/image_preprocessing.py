"""Prétraitement : redimensionnement, débruitage et options de correction des couleurs.

Ordre d'application : redimensionnement → débruitage → gray world → CLAHE → gamma.

Les options qui modifient la distribution des couleurs (gray world, CLAHE,
gamma) sont **désactivées par défaut** et signalées lorsqu'elles sont actives
(``color_modified``), car la segmentation colorimétrique exploite précisément les
couleurs d'origine (document 06 §2).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.color_spaces import ensure_rgb_uint8, lab_to_rgb, rgb_to_lab
from src.exceptions import PreprocessingError
from src.models import DenoiseMethod, PreprocessingParams


@dataclass(frozen=True)
class PreprocessedImage:
    """Image de travail prétraitée et traçabilité des opérations appliquées."""

    rgb: np.ndarray
    scale: float                      # facteur résolution de travail / résolution d'origine
    original_shape: tuple[int, int]   # (hauteur, largeur) d'origine
    operations: tuple[str, ...]
    color_modified: bool


def resize_to_max_side(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Réduit l'image à un plus grand côté ≤ ``max_side`` (jamais d'agrandissement)."""
    height, width = rgb.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale >= 1.0:
        return rgb.copy(), 1.0
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA), scale


def denoise(rgb: np.ndarray, params: PreprocessingParams) -> tuple[np.ndarray, str | None]:
    """Applique le débruitage choisi ; renvoie l'image et le libellé de l'opération."""
    method = params.denoise_method
    if method == DenoiseMethod.NONE:
        return rgb, None
    if method == DenoiseMethod.MEDIAN:
        out = cv2.medianBlur(rgb, params.median_ksize)
        return out, f"filtre médian (k = {params.median_ksize})"
    if method == DenoiseMethod.GAUSSIAN:
        out = cv2.GaussianBlur(rgb, (0, 0), params.gaussian_sigma)
        return out, f"filtre gaussien (σ = {params.gaussian_sigma:g})"
    if method == DenoiseMethod.BILATERAL:
        out = cv2.bilateralFilter(
            rgb, params.bilateral_d, params.bilateral_sigma_color, params.bilateral_sigma_space
        )
        return out, (
            f"filtre bilatéral (d = {params.bilateral_d}, σc = {params.bilateral_sigma_color:g}, "
            f"σs = {params.bilateral_sigma_space:g})"
        )
    raise PreprocessingError(f"Méthode de débruitage inconnue : {method}.")


def gray_world(rgb: np.ndarray) -> np.ndarray:
    """Balance des blancs « monde gris » : chaque canal est ramené à la moyenne globale."""
    x = rgb.astype(np.float32)
    means = x.reshape(-1, 3).mean(axis=0)
    gains = means.mean() / np.maximum(means, 1e-6)
    return np.clip(np.rint(x * gains), 0, 255).astype(np.uint8)


def clahe_on_lightness(rgb: np.ndarray, clip_limit: float, tiles: int) -> np.ndarray:
    """CLAHE appliqué à L* seulement (a* et b* inchangés)."""
    lab = rgb_to_lab(rgb)
    l8 = np.clip(np.rint(lab[..., 0] * 255.0 / 100.0), 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tiles, tiles))
    lab[..., 0] = clahe.apply(l8).astype(np.float32) * 100.0 / 255.0
    return lab_to_rgb(lab)


def apply_gamma(rgb: np.ndarray, gamma: float) -> np.ndarray:
    """Correction gamma : sortie = 255 · (entrée / 255)^(1/γ). γ > 1 éclaircit."""
    lut = np.clip(np.rint(255.0 * (np.arange(256) / 255.0) ** (1.0 / gamma)), 0, 255)
    return cv2.LUT(rgb, lut.astype(np.uint8))


def preprocess(rgb: np.ndarray, params: PreprocessingParams | None = None) -> PreprocessedImage:
    """Chaîne de prétraitement complète (document 06 §2)."""
    params = params or PreprocessingParams()
    rgb = ensure_rgb_uint8(rgb)
    original_shape = (int(rgb.shape[0]), int(rgb.shape[1]))
    operations: list[str] = []

    out, scale = resize_to_max_side(rgb, params.max_side)
    if scale < 1.0:
        operations.append(
            f"redimensionnement {original_shape[1]}×{original_shape[0]} → "
            f"{out.shape[1]}×{out.shape[0]} (INTER_AREA)"
        )
    out, label = denoise(out, params)
    if label:
        operations.append(label)
    if params.gray_world_enabled:
        out = gray_world(out)
        operations.append("balance des blancs « monde gris » (modifie les couleurs)")
    if params.clahe_enabled:
        out = clahe_on_lightness(out, params.clahe_clip, params.clahe_tiles)
        operations.append(
            f"CLAHE sur L* (clip {params.clahe_clip:g}, tuiles {params.clahe_tiles}×"
            f"{params.clahe_tiles}) (modifie les couleurs)"
        )
    if params.gamma != 1.0:
        out = apply_gamma(out, params.gamma)
        operations.append(f"gamma γ = {params.gamma:g} (modifie les couleurs)")
    return PreprocessedImage(
        rgb=np.ascontiguousarray(out),
        scale=scale,
        original_shape=original_shape,
        operations=tuple(operations),
        color_modified=params.modifies_colors,
    )

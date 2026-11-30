"""Images synthétiques à vérité terrain exacte — document 06 §8.2.

Chaque image est construite dans l'espace Lab à partir de masques nets : le
masque du membre M, le masque de la zone L et donc le pourcentage vrai
P_vrai = 100 · |L| / |M| sont connus **exactement**.

Portée : ce banc vérifie l'**implémentation** et mesure la **robustesse à des
perturbations contrôlées** (contraste, teinte, éclairage, ombre, reflet,
compression). Il **ne valide en aucun cas** la performance sur de vraies images
cliniques. Les teintes de peau proposées sont **illustratives** (non calibrées
sur des mesures colorimétriques réelles).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from PIL import Image
from pydantic import Field, model_validator

from src.color_spaces import lab_to_rgb
from src.models import FrozenModel

# Teintes de peau illustratives (L*, a*, b*) — non calibrées.
SKIN_TONE_PRESETS: dict[str, tuple[float, float, float]] = {
    "clair": (70.0, 10.0, 15.0),
    "intermediaire": (55.0, 14.0, 22.0),
    "fonce": (38.0, 12.0, 18.0),
}


class SyntheticParams(FrozenModel):
    """Paramètres de génération d'un cas synthétique."""

    width: int = Field(640, ge=128, le=4096)
    height: int = Field(480, ge=128, le=4096)
    background: Literal["uniforme", "degrade", "texture"] = "uniforme"
    background_lab: tuple[float, float, float] = (35.0, 0.0, -20.0)
    skin_lab: tuple[float, float, float] = SKIN_TONE_PRESETS["clair"]
    skin_texture_sigma: float = Field(1.5, ge=0.0, le=20.0)     # écart-type de L* (unités CIE)
    limb_radius_ratio: float = Field(0.20, gt=0.02, le=0.45)    # rayon / hauteur de l'image
    n_plaques: int = Field(3, ge=0, le=12)
    plaque_radius_px: tuple[int, int] = (18, 40)
    plaque_delta_a: float = Field(18.0, ge=-50.0, le=60.0)
    plaque_delta_l: float = Field(-6.0, ge=-40.0, le=40.0)
    scale_fraction: float = Field(0.15, ge=0.0, le=1.0)
    scale_delta_l: float = Field(15.0, ge=0.0, le=50.0)
    illumination_gradient: float = Field(0.0, ge=0.0, le=0.8)
    shadow: bool = False
    specular: bool = False
    jpeg_quality: int | None = Field(None, ge=10, le=100)
    seed: int = 0

    @model_validator(mode="after")
    def _check_radius(self) -> SyntheticParams:
        low, high = self.plaque_radius_px
        if not 2 <= low <= high:
            raise ValueError("plaque_radius_px doit vérifier 2 ≤ min ≤ max.")
        return self


@dataclass(frozen=True)
class SyntheticCase:
    rgb: np.ndarray
    body_mask: np.ndarray
    lesion_mask: np.ndarray
    true_percent: float
    params: SyntheticParams


def _smooth_noise(rng: np.random.Generator, shape: tuple[int, int], sigma: float) -> np.ndarray:
    """Bruit gaussien filtré, renormalisé à un écart-type de 1."""
    noise = rng.standard_normal(shape).astype(np.float32)
    if sigma > 0:
        noise = cv2.GaussianBlur(noise, (0, 0), sigma)
    std = float(noise.std())
    return noise / std if std > 0 else noise


def _capsule_mask(
    shape: tuple[int, int], p0: np.ndarray, p1: np.ndarray, radius: float
) -> np.ndarray:
    """Capsule = points à distance ≤ ``radius`` du segment [p0, p1] (coordonnées (x, y))."""
    height, width = shape
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    seg = p1 - p0
    t = ((xs - p0[0]) * seg[0] + (ys - p0[1]) * seg[1]) / float(seg @ seg)
    t = np.clip(t, 0.0, 1.0)
    dx = xs - (p0[0] + t * seg[0])
    dy = ys - (p0[1] + t * seg[1])
    return dx * dx + dy * dy <= radius * radius


def _plaque_mask(
    rng: np.random.Generator, shape: tuple[int, int], center: tuple[float, float], radius: float
) -> np.ndarray:
    """Tache à bords lisses : union de trois ellipses décalées autour d'un centre."""
    mask = np.zeros(shape, dtype=np.uint8)
    cx, cy = center
    for _ in range(3):
        ox, oy = rng.uniform(-0.35, 0.35, size=2) * radius
        axes = (max(2, round(radius * rng.uniform(0.6, 1.0))),
                max(2, round(radius * rng.uniform(0.4, 0.8))))
        angle = float(rng.uniform(0, 180))
        cv2.ellipse(mask, (round(cx + ox), round(cy + oy)), axes, angle, 0, 360, 1, -1)
    return mask.astype(bool)


def generate_case(params: SyntheticParams | None = None) -> SyntheticCase:
    """Génère un cas synthétique reproductible (graine fixe)."""
    params = params or SyntheticParams()
    rng = np.random.default_rng(params.seed)
    shape = (params.height, params.width)
    height, width = shape

    # Membre : capsule légèrement inclinée.
    p0 = np.array([0.12 * width, (0.55 + rng.uniform(-0.05, 0.05)) * height], dtype=np.float32)
    p1 = np.array([0.88 * width, (0.45 + rng.uniform(-0.05, 0.05)) * height], dtype=np.float32)
    body = _capsule_mask(shape, p0, p1, params.limb_radius_ratio * height)

    # Plaques à l'intérieur du membre (centres suffisamment loin du bord).
    lesion = np.zeros(shape, dtype=bool)
    if params.n_plaques > 0:
        distance = cv2.distanceTransform(body.astype(np.uint8), cv2.DIST_L2, 5)
        low, high = params.plaque_radius_px
        for _ in range(params.n_plaques):
            radius = float(rng.uniform(low, high))
            candidates = np.argwhere(distance >= 0.8 * radius)
            if candidates.size == 0:
                candidates = np.argwhere(distance >= distance.max() * 0.5)
            cy, cx = candidates[rng.integers(len(candidates))]
            lesion |= _plaque_mask(rng, shape, (float(cx), float(cy)), radius)
        lesion &= body

    # Image Lab : fond, peau texturée, plaques, squames.
    lab = np.empty((height, width, 3), dtype=np.float32)
    lab[...] = np.asarray(params.background_lab, dtype=np.float32)
    lab[..., 0] += _smooth_noise(rng, shape, 1.0)
    if params.background == "degrade":
        lab[..., 0] += np.linspace(-10.0, 10.0, width, dtype=np.float32)[None, :]
    elif params.background == "texture":
        lab[..., 0] += 6.0 * _smooth_noise(rng, shape, 4.0)

    skin = np.asarray(params.skin_lab, dtype=np.float32)
    texture = _smooth_noise(rng, shape, 1.5)
    lab[body] = skin
    lab[..., 0][body] += params.skin_texture_sigma * texture[body]
    lab[..., 1][body] += 0.5 * params.skin_texture_sigma * _smooth_noise(rng, shape, 1.5)[body]
    lab[..., 2][body] += 0.5 * params.skin_texture_sigma * _smooth_noise(rng, shape, 1.5)[body]

    if lesion.any():
        lab[..., 1][lesion] += params.plaque_delta_a
        lab[..., 0][lesion] += params.plaque_delta_l
        if params.scale_fraction > 0:
            speckle_field = _smooth_noise(rng, shape, 2.0)
            cut = np.quantile(speckle_field[lesion], 1.0 - params.scale_fraction)
            speckles = lesion & (speckle_field >= cut)
            lab[..., 0][speckles] += params.scale_delta_l
            lab[..., 1][speckles] *= 0.5
            lab[..., 2][speckles] *= 0.5

    # Perturbations contrôlées (hors vérité terrain de la zone).
    if params.shadow:
        shadow = body & ~lesion & (np.mgrid[0:height, 0:width][0] > 0.5 * height + 0.1 * height)
        shadow &= np.mgrid[0:height, 0:width][1] < 0.35 * width
        lab[..., 0][shadow] -= 18.0
    if params.specular:
        spec = np.zeros(shape, dtype=np.uint8)
        cv2.ellipse(spec, (round(0.62 * width), round(0.45 * height)),
                    (max(3, width // 40), max(2, height // 60)), 20, 0, 360, 1, -1)
        spec_mask = spec.astype(bool) & body & ~lesion
        lab[..., 0][spec_mask] = 99.0
        lab[..., 1][spec_mask] = 0.0
        lab[..., 2][spec_mask] = 0.0
    if params.illumination_gradient > 0:
        ramp = 1.0 + params.illumination_gradient * (
            np.linspace(-0.5, 0.5, width, dtype=np.float32)[None, :]
        )
        lab[..., 0] *= ramp

    lab[..., 0] = np.clip(lab[..., 0], 0.0, 100.0)
    rgb = lab_to_rgb(lab)
    if params.jpeg_quality is not None:
        buffer = io.BytesIO()
        Image.fromarray(rgb).save(buffer, format="JPEG", quality=params.jpeg_quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            rgb = np.ascontiguousarray(np.asarray(decoded.convert("RGB"), dtype=np.uint8))

    true_percent = 100.0 * int(lesion.sum()) / int(body.sum())
    return SyntheticCase(rgb=rgb, body_mask=body, lesion_mask=lesion, true_percent=true_percent,
                         params=params)

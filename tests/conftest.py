"""Fixtures communes : images synthétiques à vérité terrain exacte et encodage en mémoire.

Aucun test n'utilise d'image réelle : toutes les données sont générées.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from src.synthetic import SKIN_TONE_PRESETS, SyntheticCase, SyntheticParams, generate_case


def encode(rgb_or_img: np.ndarray | Image.Image, fmt: str = "PNG", **save_kwargs) -> bytes:
    """Encode une image (tableau ou objet Pillow) en mémoire."""
    img = rgb_or_img if isinstance(rgb_or_img, Image.Image) else Image.fromarray(rgb_or_img)
    buffer = io.BytesIO()
    img.save(buffer, format=fmt, **save_kwargs)
    return buffer.getvalue()


def noisy_rgb(height: int = 200, width: int = 240, seed: int = 0) -> np.ndarray:
    """Image RGB bruitée (non uniforme) pour les tests d'importation."""
    rng = np.random.default_rng(seed)
    return rng.integers(30, 220, size=(height, width, 3), dtype=np.uint8)


@pytest.fixture(scope="session")
def light_case() -> SyntheticCase:
    return generate_case(SyntheticParams(seed=0))


@pytest.fixture(scope="session")
def dark_case() -> SyntheticCase:
    return generate_case(SyntheticParams(skin_lab=SKIN_TONE_PRESETS["fonce"], seed=2))


@pytest.fixture(scope="session")
def no_lesion_case() -> SyntheticCase:
    return generate_case(SyntheticParams(n_plaques=0, seed=3))


@pytest.fixture(scope="session")
def perturbed_case() -> SyntheticCase:
    return generate_case(
        SyntheticParams(shadow=True, specular=True, illumination_gradient=0.3,
                        jpeg_quality=80, background="texture", seed=4)
    )

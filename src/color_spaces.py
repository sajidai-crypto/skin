"""Conversions d'espaces colorimétriques en unités physiques.

Ce module centralise les pièges d'unités d'OpenCV :

- **Lab** : calculé sur RGB *float32* ∈ [0, 1], ce qui donne L* ∈ [0, 100] et
  a*, b* signés en unités CIE (et non l'échelle 8 bits d'OpenCV, où L* ∈ [0, 255]
  et a*, b* sont décalés de 128) ;
- **HSV** : calculé sur RGB *float32*, ce qui donne H en degrés ∈ [0, 360) et
  S, V ∈ [0, 1] (et non H ∈ [0, 180) en 8 bits) ;
- **YCrCb** : en 8 bits, convention de la règle de peau de Chai & Ngan (1999).

Toutes les images en entrée sont en **RGB** ``uint8`` (aucune image BGR ne
circule entre modules).
"""

from __future__ import annotations

import cv2
import numpy as np


def ensure_rgb_uint8(rgb: np.ndarray, name: str = "image") -> np.ndarray:
    """Vérifie qu'un tableau est une image RGB ``uint8`` (H, W, 3) et la rend C-contiguë."""
    if not isinstance(rgb, np.ndarray):
        raise TypeError(f"{name} : un tableau NumPy est attendu.")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"{name} : forme (H, W, 3) attendue, reçu {rgb.shape}.")
    if rgb.dtype != np.uint8:
        raise ValueError(f"{name} : type uint8 attendu, reçu {rgb.dtype}.")
    return np.ascontiguousarray(rgb)


def to_float01(rgb: np.ndarray) -> np.ndarray:
    """RGB ``uint8`` → ``float32`` ∈ [0, 1]."""
    return rgb.astype(np.float32) / np.float32(255.0)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """RGB ``uint8`` → Lab ``float32`` (L* ∈ [0, 100], a*, b* en unités CIE, D65)."""
    return cv2.cvtColor(to_float01(ensure_rgb_uint8(rgb)), cv2.COLOR_RGB2Lab)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """Lab ``float32`` (unités CIE) → RGB ``uint8``. Les couleurs hors gamut sont écrêtées."""
    rgb = cv2.cvtColor(np.ascontiguousarray(lab, dtype=np.float32), cv2.COLOR_Lab2RGB)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB ``uint8`` → HSV ``float32`` : H en degrés ∈ [0, 360), S et V ∈ [0, 1]."""
    hsv = cv2.cvtColor(to_float01(ensure_rgb_uint8(rgb)), cv2.COLOR_RGB2HSV)
    hue = hsv[..., 0]
    hue[hue >= 360.0] -= 360.0
    return hsv


def rgb_to_ycrcb(rgb: np.ndarray) -> np.ndarray:
    """RGB ``uint8`` → YCrCb ``uint8`` (canaux dans l'ordre Y, Cr, Cb)."""
    return cv2.cvtColor(ensure_rgb_uint8(rgb), cv2.COLOR_RGB2YCrCb)


def chroma(lab: np.ndarray) -> np.ndarray:
    """Chroma C* = √(a*² + b*²)."""
    return np.hypot(lab[..., 1], lab[..., 2]).astype(np.float32)


def delta_e76(lab: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Distance ΔE₇₆ (euclidienne dans Lab) entre chaque pixel et une couleur de référence."""
    ref = np.asarray(reference, dtype=np.float32).reshape(1, 1, 3)
    return np.linalg.norm(lab.astype(np.float32) - ref, axis=-1)


def hue_in_range(hue_deg: np.ndarray, start_deg: float, end_deg: float) -> np.ndarray:
    """Appartenance à une plage de teinte **circulaire** [start, end] (bornes incluses).

    Si ``start > end``, la plage franchit 0° : p. ex. [330°, 20°] = [330°, 360°) ∪ [0°, 20°].
    """
    if start_deg <= end_deg:
        return (hue_deg >= start_deg) & (hue_deg <= end_deg)
    return (hue_deg >= start_deg) | (hue_deg <= end_deg)


def ita_degrees(l_star: float, b_star: float) -> float:
    """Angle typologique individuel ITA = arctan((L* − 50) / b*) en degrés.

    Indicateur **descriptif** de la teinte de peau (Chardon et al., 1991), utilisé
    pour stratifier une évaluation ; ce n'est pas un phototype de Fitzpatrick.
    ``arctan2`` évite la division par zéro et coïncide avec la formule usuelle si b* > 0.
    """
    return float(np.degrees(np.arctan2(l_star - 50.0, b_star)))

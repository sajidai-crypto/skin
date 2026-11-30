"""Validation des entrées : fichiers, dimensions, contenu d'image et masques.

La *validation* décide si une entrée est **acceptable** (sinon : exception
:class:`~src.exceptions.ImageValidationError` ou
:class:`~src.exceptions.MaskConsistencyError`). Elle se distingue du *contrôle
qualité* (``quality_control.py``), qui évalue la **fiabilité probable** d'un
résultat sans le bloquer.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.exceptions import ImageValidationError, MaskConsistencyError
from src.models import ImageLimits


def check_file_size(n_bytes: int, limits: ImageLimits) -> None:
    """Refuse un fichier vide ou plus lourd que ``max_upload_mb``."""
    if n_bytes <= 0:
        raise ImageValidationError("Le fichier est vide.")
    max_bytes = limits.max_upload_mb * 1024 * 1024
    if n_bytes > max_bytes:
        raise ImageValidationError(
            f"Le fichier dépasse la taille maximale autorisée ({limits.max_upload_mb} Mo).",
            f"{n_bytes} octets",
        )


def check_pixel_count(width: int, height: int, limits: ImageLimits) -> None:
    """Refuse une image dont le nombre de pixels dépasse ``max_pixels`` (protection mémoire)."""
    if width * height > limits.max_pixels:
        raise ImageValidationError(
            "L'image comporte trop de pixels pour être traitée en toute sécurité "
            f"(limite : {limits.max_pixels / 1e6:.0f} millions de pixels).",
            f"{width}×{height}",
        )


def check_dimensions(width: int, height: int, limits: ImageLimits) -> list[str]:
    """Refuse une image trop petite ; renvoie un avertissement si elle est très allongée."""
    if min(width, height) < limits.min_side:
        raise ImageValidationError(
            f"L'image est trop petite : le plus petit côté doit mesurer au moins "
            f"{limits.min_side} pixels.",
            f"{width}×{height}",
        )
    warnings: list[str] = []
    aspect = max(width, height) / min(width, height)
    if aspect > limits.max_aspect_ratio:
        warnings.append(
            f"Image très allongée (rapport {aspect:.1f} > {limits.max_aspect_ratio:.0f}) : "
            "vérifiez qu'il s'agit bien d'une photographie de peau."
        )
    return warnings


def check_not_uniform(rgb: np.ndarray, limits: ImageLimits) -> None:
    """Refuse une image quasi uniforme (écart-type des niveaux de gris < seuil)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    std = float(gray.std())
    if std < limits.uniform_std_max:
        raise ImageValidationError(
            "L'image est uniforme (aucun contenu exploitable).",
            f"écart-type des niveaux de gris = {std:.2f}",
        )


def as_bool_mask(mask: np.ndarray, shape: tuple[int, int], name: str) -> np.ndarray:
    """Convertit un masque en booléen après vérification stricte.

    Acceptés : ``bool``, ou entier à valeurs dans {0, 1} ou {0, 255}. Toute autre
    valeur, ou des dimensions différentes de ``shape``, lève
    :class:`MaskConsistencyError`.
    """
    if not isinstance(mask, np.ndarray):
        raise MaskConsistencyError(f"Le masque « {name} » doit être un tableau NumPy.")
    if mask.ndim != 2:
        raise MaskConsistencyError(
            f"Le masque « {name} » doit être en deux dimensions.", f"forme {mask.shape}"
        )
    if mask.shape != tuple(shape):
        raise MaskConsistencyError(
            f"Le masque « {name} » n'a pas les dimensions de l'image.",
            f"{mask.shape} au lieu de {tuple(shape)}",
        )
    if mask.dtype == bool:
        return mask
    if not np.issubdtype(mask.dtype, np.integer):
        raise MaskConsistencyError(
            f"Le masque « {name} » doit être booléen ou entier.", f"type {mask.dtype}"
        )
    values = np.unique(mask)
    if np.all(np.isin(values, (0, 1))) or np.all(np.isin(values, (0, 255))):
        return mask > 0
    raise MaskConsistencyError(
        f"Le masque « {name} » n'est pas binaire (valeurs attendues : 0/1 ou 0/255).",
        f"valeurs trouvées : {values[:10].tolist()}",
    )

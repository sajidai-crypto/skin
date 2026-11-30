"""Calcul du pourcentage de surface — document 06 §6.

    A_membre = Σ M          A_zone = Σ (L ∧ M)          P = 100 · A_zone / A_membre

P porte sur la **surface visible projetée** dans l'image (2D), en pixels : ce
n'est ni la surface réelle de la peau, ni la BSA, ni le PASI. Aucune conversion
en cm² n'est faite (étude au document 06 §6.3).

Zones d'exclusion (EF-63) : si un masque E est fourni, M et L sont remplacés par
M \\ E et L \\ E avant le calcul.

Intervalle de sensibilité au contour : P− et P+ sont obtenus par érosion et
dilatation d'**un pixel** (voisinage en croix) de la zone. C'est une analyse de
sensibilité, **pas un intervalle de confiance statistique**.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.exceptions import CalculationError
from src.mask_refinement import component_areas
from src.models import AreaResult
from src.validation import as_bool_mask

_CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def compute_area(
    body_mask: np.ndarray,
    lesion_mask: np.ndarray,
    exclusion_mask: np.ndarray | None = None,
) -> AreaResult:
    """Calcule P, l'intervalle [P−, P+] et les statistiques de composantes.

    Contrôles bloquants : dimensions identiques, masques binaires, membre non vide.
    Les pixels de la zone situés hors du membre ne sont pas une erreur : ils sont
    retirés et comptés (``removed_outside_px``).
    """
    if not isinstance(body_mask, np.ndarray):
        raise CalculationError("Le masque du membre doit être un tableau NumPy.")
    shape = body_mask.shape
    body = as_bool_mask(body_mask, shape, "membre")
    lesion = as_bool_mask(lesion_mask, shape, "zone")

    removed_outside = int((lesion & ~body).sum())
    excluded_px = 0
    excluded_fraction = 0.0
    if exclusion_mask is not None:
        exclusion = as_bool_mask(exclusion_mask, shape, "exclusion")
        body_total = int(body.sum())
        excluded_px = int((body & exclusion).sum())
        excluded_fraction = excluded_px / body_total if body_total else 0.0
        body = body & ~exclusion
        lesion = lesion & ~exclusion
    lesion = lesion & body

    body_px = int(body.sum())
    if body_px == 0:
        raise CalculationError(
            "Le membre (hors zones d'exclusion) est vide : le pourcentage n'est pas défini."
        )
    lesion_px = int(lesion.sum())
    percent = 100.0 * lesion_px / body_px

    lesion_u8 = lesion.astype(np.uint8)
    eroded = cv2.erode(lesion_u8, _CROSS).astype(bool) & body
    dilated = cv2.dilate(lesion_u8, _CROSS).astype(bool) & body
    percent_low = 100.0 * int(eroded.sum()) / body_px
    percent_high = 100.0 * int(dilated.sum()) / body_px

    for value in (percent, percent_low, percent_high):
        if not 0.0 <= value <= 100.0:  # pragma: no cover - garanti par construction
            raise CalculationError("Résultat hors de l'intervalle [0, 100] %.", f"{value}")

    areas = component_areas(lesion)
    return AreaResult(
        body_px=body_px,
        lesion_px=lesion_px,
        percent=percent,
        percent_low=percent_low,
        percent_high=percent_high,
        n_components=int(areas.size),
        mean_component_px=float(areas.mean()) if areas.size else 0.0,
        max_component_px=int(areas.max()) if areas.size else 0,
        removed_outside_px=removed_outside,
        excluded_px=excluded_px,
        excluded_fraction=float(excluded_fraction),
    )

"""Raffinement des masques : trous, composantes, filtres de faux positifs."""

from __future__ import annotations

import cv2
import numpy as np

from src.features import estimate_reference_skin
from src.mask_refinement import (
    fill_holes,
    keep_components_min_ratio,
    largest_component,
    refine_body_mask,
    refine_lesion_mask,
    remove_small_components,
    solidity,
)
from src.models import LesionRefinementParams, ReferenceSkinParams


def _disk(shape, center, radius):
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.circle(mask, center, radius, 1, -1)
    return mask.astype(bool)


def test_fill_holes_interior_only():
    mask = np.zeros((50, 50), dtype=bool)
    mask[10:40, 10:40] = True
    mask[20:30, 20:30] = False          # trou intérieur
    mask[0:5, 0:5] = True
    filled = fill_holes(mask)
    assert filled[20:30, 20:30].all()
    assert not filled[45:, 45:].any()   # le fond qui touche le bord reste du fond


def test_fill_holes_max_size():
    mask = np.ones((60, 60), dtype=bool)
    mask[5:8, 5:8] = False              # 9 px
    mask[20:40, 20:40] = False          # 400 px
    filled = fill_holes(mask, max_hole_px=200)
    assert filled[5:8, 5:8].all() and not filled[20:40, 20:40].any()


def test_component_selection():
    mask = np.zeros((60, 60), dtype=bool)
    mask[0:20, 0:20] = True     # 400
    mask[30:40, 30:40] = True   # 100
    mask[50:52, 50:52] = True   # 4
    assert largest_component(mask).sum() == 400
    assert keep_components_min_ratio(mask, 0.2).sum() == 500
    assert remove_small_components(mask, 50).sum() == 500
    assert not largest_component(np.zeros((5, 5), dtype=bool)).any()


def test_solidity():
    square = np.zeros((40, 40), dtype=bool)
    square[10:30, 10:30] = True
    assert solidity(square) > 0.95
    cross = np.zeros((41, 41), dtype=bool)
    cross[18:23, :] = True
    cross[:, 18:23] = True
    assert solidity(cross) < 0.6
    assert solidity(np.zeros((5, 5), dtype=bool)) == 0.0


def test_body_refinement_fills_lesion_holes_and_keeps_main_region():
    body = _disk((200, 200), (100, 100), 70)
    body &= ~_disk((200, 200), (100, 100), 25)   # plaque exclue par la règle de peau
    body |= _disk((200, 200), (10, 10), 4)       # petit fragment parasite
    refined = refine_body_mask(body)
    assert refined[100, 100]                     # le trou est réintégré au dénominateur
    assert not refined[10, 10]                   # seule la région principale est conservée


def _scene():
    """Peau uniforme bruitée dans un grand rectangle (membre), en Lab."""
    rng = np.random.default_rng(0)
    shape = (200, 300)
    lab = np.zeros((*shape, 3), dtype=np.float32)
    lab[...] = (60.0, 10.0, 15.0)
    lab += rng.normal(0.0, 0.8, size=lab.shape).astype(np.float32)
    body = np.zeros(shape, dtype=bool)
    body[20:180, 20:280] = True
    return lab, body


def test_lesion_filters():
    lab, body = _scene()
    candidate = np.zeros(body.shape, dtype=bool)

    red = _disk(body.shape, (80, 100), 12)            # plaque rouge : conservée
    lab[red, 1] = 30.0
    line = np.zeros(body.shape, dtype=bool)           # trait rouge fin : filiforme
    line[60:62, 150:230] = True
    lab[line, 1] = 30.0
    shadow = _disk(body.shape, (180, 130), 12)        # zone sombre sans rougeur : ombre
    lab[shadow, 0] = 40.0
    strip = np.zeros(body.shape, dtype=bool)          # bande au bord du membre, sans rougeur
    strip[176:180, 200:250] = True                    # à moins de 5 px du bord inférieur
    tiny = np.zeros(body.shape, dtype=bool)           # composante minuscule
    tiny[100:103, 250:253] = True
    outside = np.zeros(body.shape, dtype=bool)        # hors du membre
    outside[0:10, 0:30] = True
    for part in (red, line, shadow, strip, tiny, outside):
        candidate |= part

    specular = np.zeros(body.shape, dtype=bool)
    reference = estimate_reference_skin(lab, body, specular, ReferenceSkinParams())
    params = LesionRefinementParams(open_px=0, close_px=0, fill_holes_max_px=0)
    result = refine_lesion_mask(candidate, body, lab, specular, reference, params, k_a=2.0)

    reasons = {r.reason for r in result.removed}
    assert {"filiforme", "ombre", "bord", "taille"} <= reasons
    assert result.mask[red].all()
    assert not (result.mask & (line | shadow | strip | tiny | outside)).any()
    assert not (result.mask & ~body).any()
    assert result.n_components == 1
    assert all(r.reason_fr for r in result.removed)


def test_specular_filter():
    lab, body = _scene()
    blob = _disk(body.shape, (150, 100), 10)
    specular = blob.copy()
    reference = estimate_reference_skin(lab, body, specular, ReferenceSkinParams())
    params = LesionRefinementParams(open_px=0, close_px=0, fill_holes_max_px=0,
                                    shadow_filter=False)
    result = refine_lesion_mask(blob, body, lab, specular, reference, params, k_a=2.0)
    assert [r.reason for r in result.removed] == ["reflet"]
    assert not result.mask.any()

"""Chargement sécurisé d'une image : décodage Pillow, orientation EXIF, conversion RGB.

Garanties (document 06 §1, exigences de confidentialité) :

- le format est identifié par **décodage** et non par l'extension ;
- le nombre de pixels est contrôlé **avant** le décodage complet (bombe de
  décompression), sans modifier l'état global de Pillow ;
- l'orientation EXIF est appliquée, puis **toutes les métadonnées sont
  abandonnées** : seul le tableau de pixels est conservé ;
- le nom du fichier n'est jamais conservé dans l'objet renvoyé.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

import config
from src import validation
from src.exceptions import ImageValidationError
from src.models import ImageLimits

NEUTRAL_GRAY = (128, 128, 128)
_DECODE_ERRORS = (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError)


@dataclass(frozen=True)
class LoadedImage:
    """Image décodée, en RGB ``uint8`` à la résolution d'origine, sans métadonnées."""

    rgb: np.ndarray
    format: str
    original_mode: str
    width: int
    height: int
    n_bytes: int
    n_frames: int
    warnings: tuple[str, ...]


def _to_rgb_array(img: Image.Image) -> tuple[np.ndarray, list[str]]:
    """Convertit une image Pillow en tableau RGB ``uint8`` et signale les conversions."""
    notes: list[str] = []
    mode = img.mode
    has_transparency = mode in {"RGBA", "LA", "PA", "RGBa", "La"} or (
        mode == "P" and "transparency" in img.info
    )
    if has_transparency:
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*NEUTRAL_GRAY, 255))
        rgb_img = Image.alpha_composite(background, rgba).convert("RGB")
        notes.append("Transparence remplacée par un fond gris neutre.")
    elif mode in {"I;16", "I;16B", "I;16L", "I;16N", "I", "F"}:
        values = np.asarray(img, dtype=np.float64)
        peak = float(values.max()) if values.size else 0.0
        if peak > 255.0:
            values = values / (257.0 if peak <= 65535.0 else peak / 255.0)
        gray = np.clip(np.rint(values), 0, 255).astype(np.uint8)
        rgb_img = Image.fromarray(np.stack([gray] * 3, axis=-1))
        notes.append(
            "Image en niveaux de gris (haute dynamique) convertie en 8 bits : "
            "la segmentation colorimétrique est peu pertinente."
        )
    elif mode in {"L", "1"}:
        rgb_img = img.convert("RGB")
        notes.append(
            "Image en niveaux de gris : la segmentation colorimétrique est peu pertinente."
        )
    elif mode == "CMYK":
        rgb_img = img.convert("RGB")
        notes.append("Image CMJN convertie en RGB : les couleurs peuvent être altérées.")
    elif mode == "RGB":
        rgb_img = img
    else:
        rgb_img = img.convert("RGB")
        if mode != "P":
            notes.append(f"Mode de couleur « {mode} » converti en RGB.")
    rgb = np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8))
    return rgb, notes


def load_image_bytes(data: bytes, limits: ImageLimits | None = None) -> LoadedImage:
    """Décode une image à partir de son contenu binaire et la valide.

    Lève :class:`ImageValidationError` (message en français) si le fichier est vide,
    trop lourd, illisible, corrompu, d'un format non autorisé, trop grand en
    pixels, trop petit ou uniforme.
    """
    limits = limits or ImageLimits()
    validation.check_file_size(len(data), limits)

    with warnings.catch_warnings():
        # Le garde-fou de Pillow devient une erreur ; notre limite (plus basse) s'applique d'abord.
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        # 1) Lecture de l'en-tête uniquement : format et dimensions, sans décodage.
        try:
            with Image.open(io.BytesIO(data)) as probe:
                fmt = probe.format or ""
                width, height = probe.size
                if fmt in config.ALLOWED_IMAGE_FORMATS:
                    validation.check_pixel_count(width, height, limits)
                    probe.verify()
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ImageValidationError(
                "L'image comporte trop de pixels pour être traitée en toute sécurité.", str(exc)
            ) from exc
        except _DECODE_ERRORS as exc:
            raise ImageValidationError(
                "Le fichier n'est pas une image lisible ou il est corrompu.", type(exc).__name__
            ) from exc
        if fmt not in config.ALLOWED_IMAGE_FORMATS:
            raise ImageValidationError(
                "Format d'image non pris en charge (formats acceptés : JPEG, PNG, WEBP).",
                fmt or "inconnu",
            )

        # 2) Décodage complet (détecte la troncature), orientation, conversion RGB.
        try:
            with Image.open(io.BytesIO(data)) as img:
                img.load()
                n_frames = int(getattr(img, "n_frames", 1))
                original_mode = img.mode
                oriented = ImageOps.exif_transpose(img)
                rgb, notes = _to_rgb_array(oriented)
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise ImageValidationError(
                "L'image comporte trop de pixels pour être traitée en toute sécurité.", str(exc)
            ) from exc
        except _DECODE_ERRORS as exc:
            raise ImageValidationError(
                "L'image est tronquée ou corrompue et ne peut pas être décodée.",
                type(exc).__name__,
            ) from exc

    if n_frames > 1:
        notes.append("Image animée ou multi-pages : seule la première image est analysée.")
    out_h, out_w = rgb.shape[:2]
    notes.extend(validation.check_dimensions(out_w, out_h, limits))
    validation.check_not_uniform(rgb, limits)
    return LoadedImage(
        rgb=rgb,
        format=fmt,
        original_mode=original_mode,
        width=out_w,
        height=out_h,
        n_bytes=len(data),
        n_frames=n_frames,
        warnings=tuple(notes),
    )


def load_image_file(path: Path | str, limits: ImageLimits | None = None) -> LoadedImage:
    """Charge une image depuis le disque (taille vérifiée avant lecture).

    Le chemin n'est pas conservé dans le résultat.
    """
    limits = limits or ImageLimits()
    file_path = Path(path)
    if not file_path.is_file():
        raise ImageValidationError("Fichier introuvable.")
    validation.check_file_size(file_path.stat().st_size, limits)
    return load_image_bytes(file_path.read_bytes(), limits)

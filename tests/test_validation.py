"""Chargement et validation des images ; validation des masques."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from PIL import Image

from src.exceptions import ImageValidationError, MaskConsistencyError
from src.image_loader import LoadedImage, load_image_bytes, load_image_file
from src.models import ImageLimits
from src.validation import as_bool_mask
from tests.conftest import encode, noisy_rgb


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_accepted_formats(fmt):
    rgb = noisy_rgb()
    loaded = load_image_bytes(encode(rgb, fmt))
    assert loaded.format == fmt
    assert loaded.rgb.shape == rgb.shape and loaded.rgb.dtype == np.uint8
    assert loaded.rgb.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "TIFF"])
def test_rejected_formats(fmt):
    with pytest.raises(ImageValidationError, match="Format"):
        load_image_bytes(encode(Image.fromarray(noisy_rgb()), fmt))


def test_png_lossless_pixels_preserved():
    rgb = noisy_rgb()
    assert np.array_equal(load_image_bytes(encode(rgb, "PNG")).rgb, rgb)


def test_corrupted_and_empty():
    with pytest.raises(ImageValidationError):
        load_image_bytes(b"ceci n'est pas une image")
    with pytest.raises(ImageValidationError, match="vide"):
        load_image_bytes(b"")


def test_truncated_jpeg():
    data = encode(noisy_rgb(400, 400), "JPEG", quality=95)
    with pytest.raises(ImageValidationError):
        load_image_bytes(data[: len(data) // 2])


def test_file_too_heavy():
    limits = ImageLimits(max_upload_mb=1)
    with pytest.raises(ImageValidationError, match="taille maximale"):
        load_image_bytes(b"\x00" * (1024 * 1024 + 1), limits)


def test_too_many_pixels():
    limits = ImageLimits(max_pixels=10_000)
    with pytest.raises(ImageValidationError, match="pixels"):
        load_image_bytes(encode(noisy_rgb(200, 200)), limits)


def test_too_small():
    with pytest.raises(ImageValidationError, match="trop petite"):
        load_image_bytes(encode(noisy_rgb(100, 100)))


def test_uniform_image_rejected():
    with pytest.raises(ImageValidationError, match="uniforme"):
        load_image_bytes(encode(np.full((200, 200, 3), 128, dtype=np.uint8)))


def test_elongated_image_warns():
    loaded = load_image_bytes(encode(noisy_rgb(130, 1000)))
    assert any("allongée" in w for w in loaded.warnings)


def test_exif_orientation_applied_and_metadata_dropped():
    img = Image.fromarray(noisy_rgb(150, 200))  # largeur 200, hauteur 150
    exif = img.getexif()
    exif[0x0112] = 6  # rotation de 90° à l'affichage
    loaded = load_image_bytes(encode(img, "JPEG", exif=exif.tobytes()))
    assert (loaded.height, loaded.width) == (200, 150)
    field_names = {f.name for f in dataclasses.fields(LoadedImage)}
    assert not field_names & {"exif", "info", "filename", "path", "name"}


def test_rgba_composited_on_gray():
    rgb = noisy_rgb()
    alpha = np.full((200, 240), 255, dtype=np.uint8)
    alpha[:, :120] = 0                               # moitié gauche transparente
    loaded = load_image_bytes(encode(Image.fromarray(np.dstack([rgb, alpha]), "RGBA")))
    assert any("Transparence" in w for w in loaded.warnings)
    assert np.all(loaded.rgb[:, :120] == 128)        # fond gris neutre
    assert np.array_equal(loaded.rgb[:, 120:], rgb[:, 120:])  # partie opaque intacte


def test_fully_transparent_image_is_rejected_as_uniform():
    rgba = np.dstack([noisy_rgb(), np.zeros((200, 240), dtype=np.uint8)])
    with pytest.raises(ImageValidationError, match="uniforme"):
        load_image_bytes(encode(Image.fromarray(rgba, "RGBA")))


def test_grayscale_warns():
    gray = noisy_rgb()[..., 0]
    loaded = load_image_bytes(encode(Image.fromarray(gray, "L")))
    assert loaded.rgb.shape == (200, 240, 3)
    assert any("niveaux de gris" in w for w in loaded.warnings)


def test_16_bit_grayscale():
    rng = np.random.default_rng(0)
    gray16 = rng.integers(0, 65535, size=(200, 240), dtype=np.uint16)
    loaded = load_image_bytes(encode(Image.fromarray(gray16), "PNG"))
    assert loaded.rgb.dtype == np.uint8
    assert any("niveaux de gris" in w for w in loaded.warnings)


def test_load_from_file(tmp_path):
    path = tmp_path / "patient_nom_prenom.png"
    path.write_bytes(encode(noisy_rgb()))
    loaded = load_image_file(path)
    assert loaded.rgb.shape == (200, 240, 3)
    assert "patient" not in repr(dataclasses.replace(loaded, rgb=np.zeros(1)))
    with pytest.raises(ImageValidationError, match="introuvable"):
        load_image_file(tmp_path / "absent.png")


# ---------------------------------------------------------------------------
# Masques
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "mask",
    [np.array([[0, 1], [1, 0]], dtype=np.uint8), np.array([[0, 255], [255, 0]], dtype=np.uint8),
     np.array([[False, True], [True, False]])],
)
def test_binary_masks_accepted(mask):
    out = as_bool_mask(mask, (2, 2), "test")
    assert out.dtype == bool and out.tolist() == [[False, True], [True, False]]


def test_non_binary_mask_rejected():
    with pytest.raises(MaskConsistencyError, match="binaire"):
        as_bool_mask(np.array([[0, 2], [1, 0]], dtype=np.uint8), (2, 2), "test")
    with pytest.raises(MaskConsistencyError, match="dimensions"):
        as_bool_mask(np.zeros((3, 3), dtype=bool), (2, 2), "test")
    with pytest.raises(MaskConsistencyError):
        as_bool_mask(np.zeros((2, 2), dtype=np.float32), (2, 2), "test")

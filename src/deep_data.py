"""Données pour l'apprentissage profond : cache d'images, jeu de données, augmentations.

Choix documentés (amendement 08 §3) :

- chaque image est **redimensionnée en 256 × 256 sans recadrage** (déformation du
  rapport d'aspect, identique en apprentissage et en test) afin de conserver tout le
  champ de vue : une lésion excentrée n'est jamais coupée par un recadrage central ;
- apprentissage : recadrage aléatoire 224 (échelle 0,6–1), symétries, rotation ± 20°,
  variations modérées de luminosité, contraste et saturation, **sans variation de
  teinte** (la couleur est une information diagnostique) ;
- test : redimensionnement 224 × 224 de l'image entière.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from src.backbones import IMAGENET_MEAN, IMAGENET_STD
from src.image_loader import load_image_file

CACHE_SIZE = 256


def build_image_cache(image_paths: Sequence[Path], size: int = CACHE_SIZE) -> np.ndarray:
    """Charge (avec validation) et redimensionne les images en ``size × size`` (uint8)."""
    cache = np.empty((len(image_paths), size, size, 3), dtype=np.uint8)
    for index, path in enumerate(image_paths):
        rgb = load_image_file(path).rgb
        cache[index] = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return cache


def save_cache(path: Path, images: np.ndarray, image_files: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, images=images, image_files=np.array(list(image_files)))


def load_cache(path: Path) -> tuple[np.ndarray, list[str]]:
    with np.load(path, allow_pickle=False) as data:
        return data["images"], [str(f) for f in data["image_files"]]


def train_transform(input_size: int = 224) -> v2.Compose:
    return v2.Compose([
        v2.ToImage(),
        v2.RandomResizedCrop(input_size, scale=(0.6, 1.0), antialias=True),
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomRotation(20),
        v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def eval_transform(input_size: int = 224) -> v2.Compose:
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((input_size, input_size), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class CachedImageDataset(Dataset):
    """Images du cache (sous-ensemble ``indices``) avec leurs étiquettes."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, indices: Sequence[int],
                 transform: v2.Compose) -> None:
        self.images = images
        self.labels = labels
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, int]:
        index = int(self.indices[item])
        return self.transform(self.images[index]), int(self.labels[index])

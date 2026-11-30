"""Grad-CAM (Selvaraju et al., 2017) pour les quatre backbones comparés.

Carte d'activation pondérée par les gradients de la classe cible, calculée sur la
dernière couche convolutive (CNN) ou sur la dernière couche de normalisation de
l'encodeur (ViT, tokens remis en grille 14 × 14 sans le token de classe).

Usage qualitatif uniquement : une carte Grad-CAM indique les régions qui
influencent le score, pas une segmentation de lésion.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from matplotlib import colormaps
from torch import nn


def target_layer(model: nn.Module, name: str) -> nn.Module:
    if name == "resnet50":
        return model.layer4[-1]
    if name == "densenet121":
        return model.features.norm5
    if name == "efficientnet_b0":
        return model.features[-1]
    if name == "vit_b_16":
        return model.encoder.layers[-1].ln_1
    raise ValueError(f"Backbone inconnu : {name}")


def _to_grid(activation: torch.Tensor, is_vit: bool) -> torch.Tensor:
    """(B, C, H, W) pour un CNN ; tokens (B, 1 + N, C) → (B, C, √N, √N) pour un ViT."""
    if not is_vit:
        return activation
    tokens = activation[:, 1:, :]
    side = int(math.isqrt(tokens.shape[1]))
    return tokens.reshape(tokens.shape[0], side, side, tokens.shape[2]).permute(0, 3, 1, 2)


class GradCAM:
    def __init__(self, model: nn.Module, name: str) -> None:
        self.model = model.eval()
        self.is_vit = name == "vit_b_16"
        self._activation: torch.Tensor | None = None
        self._handle = target_layer(model, name).register_forward_hook(self._save)

    def _save(self, _module, _inputs, output) -> None:
        output.retain_grad()
        self._activation = output

    def remove(self) -> None:
        self._handle.remove()

    def __call__(self, image: torch.Tensor, class_index: int) -> np.ndarray:
        """Carte normalisée dans [0, 1], à la taille de ``image`` (1, 3, H, W)."""
        self.model.zero_grad(set_to_none=True)
        image = image.requires_grad_(False)
        logits = self.model(image)
        logits[0, class_index].backward()
        activation = _to_grid(self._activation, self.is_vit)
        gradient = _to_grid(self._activation.grad, self.is_vit)
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = nn.functional.interpolate(cam, size=image.shape[-2:], mode="bilinear",
                                        align_corners=False)[0, 0].detach()
        cam = cam - cam.min()
        peak = float(cam.max())
        return (cam / peak).cpu().numpy() if peak > 0 else cam.cpu().numpy()


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Superposition de la carte (palette séquentielle « magma ») sur l'image RGB uint8."""
    colored = (colormaps["magma"](cam)[..., :3] * 255.0).astype(np.float32)
    mixed = (1.0 - alpha) * rgb.astype(np.float32) + alpha * colored
    return np.clip(np.rint(mixed), 0, 255).astype(np.uint8)

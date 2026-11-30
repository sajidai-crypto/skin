"""Registre des backbones comparés (amendement 08 §2) et mesures de coût.

Les modèles sont construits **sans téléchargement** : les poids ImageNet sont
chargés depuis des fichiers locaux (``models/pretrained/<nom>.pth``) produits une
fois par ``scripts/download_weights.py``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode
from torchvision import models


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    label: str
    family: str
    builder: Callable[..., nn.Module]
    weights: str                     # identifiant torchvision des poids ImageNet
    head_path: tuple[str | int, ...]  # chemin de la couche de classification finale
    input_size: int = 224


BACKBONES: dict[str, BackboneSpec] = {
    "resnet50": BackboneSpec("resnet50", "ResNet-50", "CNN (residual)", models.resnet50,
                             "ResNet50_Weights.IMAGENET1K_V2", ("fc",)),
    "densenet121": BackboneSpec("densenet121", "DenseNet-121", "CNN (dense)",
                                models.densenet121, "DenseNet121_Weights.IMAGENET1K_V1",
                                ("classifier",)),
    "efficientnet_b0": BackboneSpec("efficientnet_b0", "EfficientNet-B0",
                                    "CNN (compound scaling)", models.efficientnet_b0,
                                    "EfficientNet_B0_Weights.IMAGENET1K_V1", ("classifier", 1)),
    "vit_b_16": BackboneSpec("vit_b_16", "ViT-B/16", "Vision Transformer", models.vit_b_16,
                             "ViT_B_16_Weights.IMAGENET1K_V1", ("heads", "head")),
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _parent_and_key(model: nn.Module, path: tuple[str | int, ...]) -> tuple[nn.Module, str | int]:
    parent: nn.Module = model
    for step in path[:-1]:
        parent = parent[step] if isinstance(step, int) else getattr(parent, step)
    return parent, path[-1]


def get_head(model: nn.Module, spec: BackboneSpec) -> nn.Linear:
    parent, key = _parent_and_key(model, spec.head_path)
    head = parent[key] if isinstance(key, int) else getattr(parent, key)
    if not isinstance(head, nn.Linear):
        raise TypeError(f"Couche finale inattendue pour {spec.name} : {type(head).__name__}")
    return head


def set_head(model: nn.Module, spec: BackboneSpec, module: nn.Module) -> None:
    parent, key = _parent_and_key(model, spec.head_path)
    if isinstance(key, int):
        parent[key] = module
    else:
        setattr(parent, key, module)


def build_model(name: str, num_classes: int, pretrained_path: Path | None = None) -> nn.Module:
    """Backbone avec une nouvelle tête linéaire à ``num_classes`` sorties.

    ``pretrained_path`` : fichier local des poids ImageNet (``None`` = initialisation
    aléatoire, réservée aux tests).
    """
    if name not in BACKBONES:
        raise ValueError(f"Backbone inconnu : {name}")
    spec = BACKBONES[name]
    model = spec.builder(weights=None)
    if pretrained_path is not None:
        state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    in_features = get_head(model, spec).in_features
    set_head(model, spec, nn.Linear(in_features, num_classes))
    return model


def feature_dim(model: nn.Module, name: str) -> int:
    return get_head(model, BACKBONES[name]).in_features


def as_feature_extractor(model: nn.Module, name: str) -> nn.Module:
    """Remplace la tête par l'identité : la sortie devient le vecteur de l'avant-dernière couche."""
    set_head(model, BACKBONES[name], nn.Identity())
    return model


def head_parameters(model: nn.Module, name: str) -> list[nn.Parameter]:
    return list(get_head(model, BACKBONES[name]).parameters())


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def count_gflops(model: nn.Module, input_size: int = 224) -> float:
    """GFLOPs d'une passe avant pour une image (FLOPs = 2 × multiplications-additions)."""
    model = model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(torch.zeros(1, 3, input_size, input_size))
    return counter.get_total_flops() / 1e9


def time_inference(model: nn.Module, device: torch.device, batch_size: int = 32,
                   input_size: int = 224, repeats: int = 20) -> float:
    """Temps d'inférence médian par image (ms), après échauffement."""
    model = model.eval().to(device)
    x = torch.randn(batch_size, 3, input_size, input_size, device=device)
    use_amp = device.type == "cuda"
    times = []
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
        for i in range(repeats + 5):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= 5:
                times.append(time.perf_counter() - start)
    times.sort()
    return 1000.0 * times[len(times) // 2] / batch_size

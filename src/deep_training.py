"""Entraînement, prédiction et extraction de caractéristiques (amendement 08 §3).

- AdamW avec deux taux d'apprentissage (backbone / tête), décroissance cosinus ;
- entropie croisée pondérée par l'inverse des effectifs de classe ;
- précision mixte bfloat16 sur GPU ;
- arrêt précoce sur l'exactitude équilibrée de validation (départage : perte de
  validation la plus faible) ; les poids de la meilleure époque sont restaurés.
"""

from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from pydantic import Field
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.models import FrozenModel


class TrainConfig(FrozenModel):
    epochs: int = Field(30, ge=1, le=500)
    batch_size: int = Field(32, ge=1, le=1024)
    lr_backbone: float = Field(1e-4, gt=0.0, le=1.0)
    lr_head: float = Field(1e-3, gt=0.0, le=1.0)
    weight_decay: float = Field(0.01, ge=0.0, le=1.0)
    patience: int = Field(7, ge=1, le=500)
    mixed_precision: bool = True
    num_workers: int = Field(0, ge=0, le=32)


@dataclass
class TrainResult:
    best_epoch: int
    best_val_balanced_accuracy: float
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Poids inverses des effectifs, normalisés pour une moyenne de 1 (classes présentes)."""
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    weights = np.where(counts > 0, counts.sum() / np.maximum(counts, 1) / n_classes, 0.0)
    present = weights > 0
    weights[present] /= weights[present].mean()
    return torch.tensor(weights, dtype=torch.float32)


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=enabled and device.type == "cuda")


@torch.no_grad()
def predict_proba(model: nn.Module, dataset: Dataset, device: torch.device,
                  batch_size: int = 64, mixed_precision: bool = True) -> np.ndarray:
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    outputs = []
    for x, _ in loader:
        with _autocast(device, mixed_precision):
            logits = model(x.to(device, non_blocking=True))
        outputs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(outputs, axis=0)


@torch.no_grad()
def extract_features(model: nn.Module, dataset: Dataset, device: torch.device,
                     batch_size: int = 64, mixed_precision: bool = True) -> np.ndarray:
    """Vecteurs de l'avant-dernière couche (modèle passé par ``as_feature_extractor``)."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    feats = []
    for x, _ in loader:
        with _autocast(device, mixed_precision):
            out = model(x.to(device, non_blocking=True))
        feats.append(out.float().cpu().numpy())
    return np.concatenate(feats, axis=0)


def train_model(
    model: nn.Module,
    head_params: list[nn.Parameter],
    train_set: Dataset,
    val_set: Dataset,
    val_labels: np.ndarray,
    weights: torch.Tensor,
    config: TrainConfig,
    device: torch.device,
    seed: int = 0,
) -> TrainResult:
    """Fine-tuning complet avec arrêt précoce ; le modèle garde les meilleurs poids."""
    set_seed(seed)
    model.to(device)
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": backbone_params, "lr": config.lr_backbone},
         {"params": head_params, "lr": config.lr_head}],
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True, drop_last=False,
                        generator=generator, num_workers=config.num_workers,
                        persistent_workers=config.num_workers > 0)

    best_state = copy.deepcopy(model.state_dict())
    best = (-1.0, float("inf"))
    best_epoch, stale = 0, 0
    history: list[dict] = []
    start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, config.mixed_precision):
                loss = criterion(model(x).float(), y)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * x.shape[0]
            count += x.shape[0]
        scheduler.step()

        proba = predict_proba(model, val_set, device, mixed_precision=config.mixed_precision)
        # Perte de validation pondérée (mêmes poids de classe qu'en apprentissage).
        log_proba = torch.log(torch.from_numpy(proba).clamp_min(1e-8))
        val_loss = float(nn.functional.nll_loss(
            log_proba, torch.from_numpy(val_labels).long(), weight=weights))
        val_bacc = float(balanced_accuracy_score(val_labels, proba.argmax(axis=1)))
        history.append({"epoch": epoch, "train_loss": total / max(count, 1),
                        "val_loss": val_loss, "val_balanced_accuracy": val_bacc})
        if (val_bacc, -val_loss) > (best[0], -best[1]):
            best = (val_bacc, val_loss)
            best_state = copy.deepcopy(model.state_dict())
            best_epoch, stale = epoch, 0
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(best_state)
    return TrainResult(best_epoch=best_epoch, best_val_balanced_accuracy=best[0],
                       history=history, seconds=round(time.perf_counter() - start, 1))

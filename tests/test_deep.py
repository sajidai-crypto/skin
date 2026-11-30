"""Modules d'apprentissage profond : backbones, données, entraînement (CPU, sans poids).

Ignorés si PyTorch n'est pas installé (``requirements-deep.txt``).
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from src.backbones import (  # noqa: E402
    BACKBONES,
    as_feature_extractor,
    build_model,
    count_gflops,
    count_parameters,
    feature_dim,
    head_parameters,
)
from src.classification import paired_bootstrap_difference  # noqa: E402
from src.deep_data import (  # noqa: E402
    CachedImageDataset,
    eval_transform,
    load_cache,
    save_cache,
    train_transform,
)
from src.deep_training import (  # noqa: E402
    TrainConfig,
    class_weights,
    predict_proba,
    set_seed,
    train_model,
)

EXPECTED_DIMS = {"resnet50": 2048, "densenet121": 1024, "efficientnet_b0": 1280,
                 "vit_b_16": 768}


@pytest.mark.parametrize("name", list(BACKBONES))
def test_backbone_heads_and_features(name):
    model = build_model(name, 5, pretrained_path=None)
    assert feature_dim(model, name) == EXPECTED_DIMS[name]
    assert len(head_parameters(model, name)) == 2              # poids et biais de la tête
    model.eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 5)
        extractor = as_feature_extractor(model, name)
        assert extractor(torch.zeros(1, 3, 224, 224)).shape == (1, EXPECTED_DIMS[name])


def test_costs_are_measured():
    model = build_model("efficientnet_b0", 2)
    assert 3.5 < count_parameters(model) / 1e6 < 5.5           # ≈ 4 M sans la tête ImageNet
    assert 0.5 < count_gflops(model) < 1.5                      # ≈ 0,8 GFLOPs à 224 px


def test_unknown_backbone():
    with pytest.raises(ValueError):
        build_model("alexnet", 2)


def test_pretrained_weights_roundtrip(tmp_path):
    reference = build_model("efficientnet_b0", 1000)
    path = tmp_path / "w.pth"
    # Poids au format torchvision (tête ImageNet à 1 000 classes).
    torch.save(reference.state_dict(), path)
    loaded = build_model("efficientnet_b0", 3, pretrained_path=path)
    a = dict(reference.named_parameters())["features.0.0.weight"]
    b = dict(loaded.named_parameters())["features.0.0.weight"]
    assert torch.equal(a, b)


def test_transforms_and_dataset():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(4, 256, 256, 3), dtype=np.uint8)
    labels = np.array([0, 1, 0, 1])
    for transform in (train_transform(), eval_transform()):
        dataset = CachedImageDataset(images, labels, [1, 3], transform)
        x, y = dataset[0]
        assert x.shape == (3, 224, 224) and x.dtype == torch.float32 and y == 1
        assert len(dataset) == 2


def test_cache_roundtrip(tmp_path):
    images = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    save_cache(tmp_path / "c.npz", images, ["a.png", "b.png"])
    loaded, files = load_cache(tmp_path / "c.npz")
    assert files == ["a.png", "b.png"] and loaded.shape == images.shape


def test_class_weights():
    w = class_weights(np.array([0, 0, 0, 1]), 3)
    assert w[2] == 0.0 and w[1] > w[0]
    assert float(w[w > 0].mean()) == pytest.approx(1.0)


class _Tiny(nn.Module):
    """Petit réseau pour tester la boucle d'entraînement en quelques secondes."""

    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 8, 5, stride=4), nn.ReLU(),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        return self.head(self.body(x))


def test_training_learns_color_and_restores_best():
    set_seed(0)
    rng = np.random.default_rng(0)
    images = np.zeros((40, 256, 256, 3), dtype=np.uint8)
    labels = np.array([i % 2 for i in range(40)])
    images[labels == 1, ..., 0] = 200                 # classe 1 : rouge
    images[labels == 0, ..., 2] = 200                 # classe 0 : bleu
    images = np.clip(images + rng.integers(0, 30, images.shape), 0, 255).astype(np.uint8)
    model = _Tiny()
    config = TrainConfig(epochs=8, batch_size=8, lr_backbone=1e-2, lr_head=1e-2, patience=3,
                         mixed_precision=False)
    train = CachedImageDataset(images, labels, np.arange(30), eval_transform())
    val = CachedImageDataset(images, labels, np.arange(30, 40), eval_transform())
    result = train_model(model, list(model.head.parameters()), train, val, labels[30:],
                         class_weights(labels[:30], 2), config, torch.device("cpu"))
    assert result.best_val_balanced_accuracy == 1.0
    assert 1 <= result.best_epoch <= len(result.history) <= 8
    proba = predict_proba(model, val, torch.device("cpu"), mixed_precision=False)
    assert proba.shape == (10, 2) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert (proba.argmax(axis=1) == labels[30:]).all()


@pytest.mark.parametrize("name", list(BACKBONES))
def test_gradcam_maps(name):
    from src.gradcam import GradCAM, overlay

    set_seed(0)
    model = build_model(name, 2)
    cam = GradCAM(model, name)
    heat = cam(torch.rand(1, 3, 224, 224), class_index=1)
    cam.remove()
    assert heat.shape == (224, 224)
    assert float(heat.min()) >= 0.0 and float(heat.max()) <= 1.0
    mixed = overlay(np.zeros((224, 224, 3), dtype=np.uint8), heat)
    assert mixed.shape == (224, 224, 3) and mixed.dtype == np.uint8


def test_paired_bootstrap_difference():
    y = np.array([0, 1] * 50)
    good = np.eye(2)[y]
    bad = np.eye(2)[1 - y]
    result = paired_bootstrap_difference(
        y, good, bad, lambda t, p: float((p.argmax(1) == t).mean()), n_boot=200)
    assert result["difference"] == pytest.approx(1.0)
    assert result["p_value"] == pytest.approx(0.0)

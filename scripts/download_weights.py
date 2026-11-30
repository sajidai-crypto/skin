"""Téléchargement unique des poids ImageNet des backbones comparés (amendement 08 §5).

Les poids sont obtenus par l'API officielle de torchvision (URL et empreinte
vérifiées par torchvision), puis enregistrés dans ``models/pretrained/<nom>.pth``
avec un manifeste (URL, SHA-256, métadonnées). Le code de ``src/`` charge ensuite
ces fichiers locaux sans aucun accès réseau.

Exemple (depuis ``psoriasis_surface_app``) :

    .venv\\Scripts\\python.exe -I scripts\\download_weights.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUT_DIR = PROJECT_ROOT / "models" / "pretrained"
# Cache de torch.hub dans le projet (et non dans le profil utilisateur).
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "models" / "torch_cache"))

import torch  # noqa: E402
from torchvision.models import get_weight  # noqa: E402

from src.backbones import BACKBONES, build_model  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    force = "--force" in sys.argv[1:]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, spec in BACKBONES.items():
        weights = get_weight(spec.weights)
        target = OUT_DIR / f"{name}.pth"
        if force or not target.exists():
            # Construction par le constructeur officiel : torchvision y corrige les noms de
            # clés hérités (cas de DenseNet), ce que get_state_dict() seul ne fait pas.
            model = spec.builder(weights=weights)
            torch.save(model.state_dict(), target)
        # Vérification : le fichier se recharge dans l'architecture du projet.
        build_model(name, 2, target)
        meta = weights.meta
        manifest[name] = {
            "torchvision_weights": spec.weights,
            "url": weights.url,
            "sha256": sha256(target),
            "num_params": meta.get("num_params"),
            "imagenet_acc@1": meta.get("_metrics", {}).get("ImageNet-1K", {}).get("acc@1"),
            "gflops_torchvision": meta.get("_ops"),
            "recipe": meta.get("recipe"),
        }
        print(f"{name:16s} {target.stat().st_size / 1e6:7.1f} Mo  {weights.url}")
    (OUT_DIR / "weights_manifest.json").write_text(json.dumps(manifest, indent=2),
                                                   encoding="utf-8")
    print(f"Manifeste : {OUT_DIR / 'weights_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Configuration globale de l'application ESPACE.

Ce module centralise :

- l'identité de l'application (nom, version, avertissement) ;
- les chemins du projet ;
- les limites techniques d'importation des images ;
- les constantes d'affichage (palette adaptée aux daltoniens).

Les paramètres *algorithmiques* (prétraitement, segmentation, nettoyage)
sont définis sous forme de modèles Pydantic dans ``src/models.py`` : leurs
valeurs par défaut y sont documentées et réglables depuis l'interface.

Ce module ne dépend que de la bibliothèque standard : il peut être importé
partout (interface, cœur métier, scripts, tests) sans effet de bord.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Identité de l'application
# ---------------------------------------------------------------------------
APP_NAME: Final[str] = "ESPACE"
APP_FULL_NAME: Final[str] = (
    "Estimation de la Surface Psoriasique par Analyse Colorimétrique Expérimentale"
)
APP_VERSION: Final[str] = "0.1.0"

DISCLAIMER_SHORT: Final[str] = (
    "Usage expérimental et pédagogique uniquement — ne constitue pas un diagnostic médical."
)
DISCLAIMER_LONG: Final[str] = (
    "ESPACE est un outil expérimental de recherche et d'enseignement. Il détecte des "
    "régions cutanées visuellement candidates selon des critères colorimétriques et "
    "texturaux, sans aucune capacité d'identification médicale. Les pourcentages "
    "affichés portent sur la surface visible projetée dans l'image (2D) et non sur la "
    "surface réelle de la peau. Ils ne remplacent en aucun cas l'évaluation d'un "
    "professionnel de santé."
)

# ---------------------------------------------------------------------------
# Chemins (pathlib uniquement, aucun chemin absolu codé en dur)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
ASSETS_DIR: Final[Path] = PROJECT_ROOT / "assets"
DOCUMENTATION_DIR: Final[Path] = PROJECT_ROOT / "documentation"
SAMPLE_IMAGES_DIR: Final[Path] = PROJECT_ROOT / "sample_images"
SYNTHETIC_IMAGES_DIR: Final[Path] = SAMPLE_IMAGES_DIR / "synthetic"
OUTPUTS_DIR: Final[Path] = PROJECT_ROOT / "outputs"

# Jeu de données externe (non versionné). Par défaut : ../dataset à côté du
# dossier de l'application ; peut être redéfini par la variable d'environnement
# ESPACE_DATASET_DIR.
DATASET_DIR: Final[Path] = Path(
    os.environ.get("ESPACE_DATASET_DIR", str(PROJECT_ROOT.parent / "dataset"))
)

# ---------------------------------------------------------------------------
# Limites d'importation (cf. spécifications EF-01 à EF-07, ENF-37/38)
# ---------------------------------------------------------------------------
MAX_UPLOAD_MB: Final[int] = 25          # doit rester cohérent avec .streamlit/config.toml
MIN_IMAGE_SIDE_PX: Final[int] = 128
MAX_IMAGE_PIXELS: Final[int] = 50_000_000
MAX_ASPECT_RATIO: Final[float] = 6.0
UNIFORM_IMAGE_STD_MAX: Final[float] = 2.0   # écart-type des niveaux de gris (0-255)

# Formats acceptés, identifiés par décodage (Pillow) et non par l'extension.
ALLOWED_IMAGE_FORMATS: Final[frozenset[str]] = frozenset({"JPEG", "PNG", "WEBP"})
ALLOWED_EXTENSIONS: Final[tuple[str, ...]] = ("jpg", "jpeg", "png", "webp")

# ---------------------------------------------------------------------------
# Traitement
# ---------------------------------------------------------------------------
WORKING_MAX_SIDE_PX: Final[int] = 1024      # résolution de travail (côté max.)
GRABCUT_MAX_SIDE_PX: Final[int] = 512       # GrabCut sur image réduite (performance)
RANDOM_SEED: Final[int] = 0                 # reproductibilité (K-means, GrabCut)

# ---------------------------------------------------------------------------
# Session et historique (ENF-55)
# ---------------------------------------------------------------------------
HISTORY_MAX_ENTRIES: Final[int] = 50
HISTORY_THUMBNAIL_PX: Final[int] = 256

# ---------------------------------------------------------------------------
# Palette d'affichage (inspirée d'Okabe-Ito, adaptée aux daltoniens) — RGB
# ---------------------------------------------------------------------------
COLOR_BODY_CONTOUR: Final[tuple[int, int, int]] = (0, 114, 178)     # bleu #0072B2
COLOR_LESION_FILL: Final[tuple[int, int, int]] = (240, 228, 66)     # jaune #F0E442
COLOR_LESION_CONTOUR: Final[tuple[int, int, int]] = (30, 30, 30)    # quasi-noir
COLOR_REMOVED: Final[tuple[int, int, int]] = (204, 121, 167)        # rose #CC79A7
OVERLAY_ALPHA: Final[float] = 0.45

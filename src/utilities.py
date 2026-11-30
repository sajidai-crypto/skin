"""Utilitaires : identifiants aléatoires, horodatage, empreintes, versions, chronométrage.

Aucune fonction de ce module ne manipule de nom de fichier ni de donnée identifiante.
"""

from __future__ import annotations

import hashlib
import secrets
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib import metadata

from pydantic import BaseModel

TRACKED_DISTRIBUTIONS = (
    "opencv-python-headless",
    "numpy",
    "scipy",
    "scikit-image",
    "scikit-learn",
    "pillow",
    "pydantic",
)


def new_analysis_id() -> str:
    """Identifiant aléatoire de 12 caractères hexadécimaux (sans lien avec le fichier)."""
    return secrets.token_hex(6)


def utc_timestamp() -> str:
    """Horodatage ISO 8601 en UTC, à la seconde."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def params_hash(params: BaseModel) -> str:
    """Empreinte SHA-256 (16 premiers caractères) de la sérialisation JSON des paramètres."""
    payload = params.model_dump_json().encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def library_versions() -> dict[str, str]:
    """Versions des bibliothèques scientifiques installées (traçabilité des résultats)."""
    versions: dict[str, str] = {}
    for name in TRACKED_DISTRIBUTIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "absente"
    return versions


@contextmanager
def timed(timings_ms: dict[str, float], step: str) -> Iterator[None]:
    """Mesure la durée d'une étape (millisecondes) dans ``timings_ms[step]``."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings_ms[step] = round(1000.0 * (time.perf_counter() - start), 1)

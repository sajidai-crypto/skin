"""Tests d'architecture : règles structurelles du projet (ENF-19, ENF-30, ENF-41)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_FILES = sorted((PROJECT_ROOT / "src").rglob("*.py"))
APP_FILES = SRC_FILES + sorted((PROJECT_ROOT / "ui").rglob("*.py")) + [PROJECT_ROOT / "app.py"]

NETWORK_MODULES = {"requests", "urllib", "http", "httpx", "socket", "aiohttp", "ftplib", "smtplib"}
FORBIDDEN_CALLS = {"eval", "exec"}


def _imported_roots(path: Path) -> set[str]:
    """Modules de premier niveau importés par un fichier Python."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


@pytest.mark.parametrize("path", SRC_FILES, ids=lambda p: p.name)
def test_src_does_not_import_streamlit(path: Path) -> None:
    """Le cœur métier doit rester utilisable sans interface (ENF-19)."""
    assert "streamlit" not in _imported_roots(path)


@pytest.mark.parametrize("path", APP_FILES, ids=lambda p: p.name)
def test_no_network_library(path: Path) -> None:
    """Aucune bibliothèque réseau dans l'application (ENF-30)."""
    assert not (_imported_roots(path) & NETWORK_MODULES)


@pytest.mark.parametrize("path", APP_FILES, ids=lambda p: p.name)
def test_no_dynamic_code_execution(path: Path) -> None:
    """Aucun eval/exec (ENF-41)."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    calls = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not (calls & FORBIDDEN_CALLS)


def test_streamlit_privacy_settings() -> None:
    """Serveur local uniquement et télémétrie désactivée (ENF-31, ENF-32)."""
    import tomllib

    import config

    settings = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text("utf-8"))
    assert settings["server"]["address"] == "localhost"
    assert settings["browser"]["gatherUsageStats"] is False
    assert settings["server"]["maxUploadSize"] == config.MAX_UPLOAD_MB

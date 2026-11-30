"""Tests de fumée de l'interface Streamlit (sans navigateur, via AppTest)."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

import config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_app_starts_without_exception() -> None:
    """L'application démarre et affiche la page d'accueil sans erreur."""
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert app.title[0].value == config.APP_NAME


def test_disclaimer_is_displayed() -> None:
    """L'avertissement d'usage expérimental est visible (EF-58, ENF-47)."""
    app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    app.run()
    messages = [element.value for element in (*app.info, *app.warning)]
    assert config.DISCLAIMER_SHORT in messages
    assert config.DISCLAIMER_LONG in messages


def test_drawing_canvas_accepts_background_image() -> None:
    """Le composant de dessin accepte une image de fond avec la version de Streamlit figée.

    Vérifie l'absence d'erreur côté Python (cause historique d'incompatibilité).
    Le rendu interactif dans le navigateur est vérifié manuellement (Phase E).
    """

    def canvas_script() -> None:
        import numpy as np
        from PIL import Image
        from streamlit_drawable_canvas import st_canvas

        background = Image.fromarray(np.full((64, 96, 3), 200, dtype=np.uint8))
        st_canvas(
            background_image=background,
            drawing_mode="freedraw",
            height=64,
            width=96,
            key="canvas_smoke",
        )

    app = AppTest.from_function(canvas_script, default_timeout=30)
    app.run()
    assert not app.exception

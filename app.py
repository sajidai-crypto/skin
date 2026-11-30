"""Point d'entrée Streamlit d'ESPACE.

Lancement : ``streamlit run app.py`` (ou ``scripts\\run_app.bat``).

Ce fichier ne contient aucune logique de traitement d'image : il configure la
page, déclare la navigation et affiche les éléments communs (barre latérale,
avertissement permanent). Chaque page est un module de ``ui/pages``.

Phase B : seule la page d'accueil est enregistrée. Les pages d'analyse
(importation → résultats), l'historique et la documentation seront ajoutées
en Phase D, une fois les modules de traitement (Phase C) disponibles.
"""

from __future__ import annotations

import streamlit as st

import config

st.set_page_config(
    page_title=f"{config.APP_NAME} — Estimation de surface cutanée",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    st.Page("ui/pages/p1_accueil.py", title="Accueil", icon=":material/home:", default=True),
]

navigation = st.navigation(PAGES)

with st.sidebar:
    st.markdown(f"### {config.APP_NAME}")
    st.caption(f"Version {config.APP_VERSION}")
    st.info(config.DISCLAIMER_SHORT, icon=":material/info:")

navigation.run()

"""Page 1 — Accueil : présentation du projet, méthodologie et avertissement."""

from __future__ import annotations

import streamlit as st

import config

st.title(config.APP_NAME)
st.markdown(f"**{config.APP_FULL_NAME}**")

st.markdown(
    "ESPACE estime, à partir d'une photographie, le **pourcentage de la surface visible "
    "d'un membre** occupé par des **zones cutanées visuellement candidates**, avec le "
    "psoriasis en plaques comme cas d'étude. Toutes les méthodes sont des méthodes "
    "classiques et explicables de traitement d'image, exécutées localement."
)

st.warning(config.DISCLAIMER_LONG, icon=":material/warning:")

st.subheader("Objectifs")
st.markdown(
    "- Segmenter automatiquement le **membre** visible, qui sert de surface de référence.\n"
    "- Segmenter automatiquement les **zones candidates** à l'intérieur du membre, "
    "avec plusieurs méthodes comparables.\n"
    "- Permettre la **correction manuelle** des masques.\n"
    "- Calculer le pourcentage avec **contrôle qualité** et traçabilité des paramètres.\n"
    "- Exporter les résultats **sans donnée identifiante**."
)

st.subheader("Méthodologie")
col_pre, col_body, col_lesion, col_area = st.columns(4)
with col_pre:
    st.markdown("**1. Prétraitement**")
    st.caption("Redimensionnement contrôlé, débruitage ; options expérimentales signalées.")
with col_body:
    st.markdown("**2. Membre**")
    st.caption("Règle de peau YCrCb, modèle de fond, GrabCut hybride ; remplissage des trous.")
with col_lesion:
    st.markdown("**3. Zone candidate**")
    st.caption(
        "HSV, Lab, score combiné (érythème, squames, texture), K-means ; "
        "seuils relatifs à la peau du sujet."
    )
with col_area:
    st.markdown("**4. Calcul**")
    st.latex(r"P = \frac{A_{\text{zone}}}{A_{\text{membre}}} \times 100")

st.divider()
st.info(
    "Version en cours de développement (phase d'initialisation). Les pages d'analyse "
    "seront disponibles après l'intégration des modules de traitement.",
    icon=":material/construction:",
)

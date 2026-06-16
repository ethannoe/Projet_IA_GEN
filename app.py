from __future__ import annotations

import streamlit as st
from ui import components as ui

st.set_page_config(page_title="AISCA — Navigator", page_icon="🧭", layout="wide")

assets = ui.load_assets()
ui.inject_css()
ui.render_sidebar()
ui.ensure_state(assets["referentiel"])

# ── Hero ──────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
      <div class="hero-eyebrow">AISCA &nbsp;·&nbsp; Évaluation Data &amp; IA</div>
      <h1>Découvrez votre profil<br>Data &amp; IA en 15 questions</h1>
      <p class="hero-desc">
        Analyse sémantique SBERT, scoring par domaine, recommandations métiers personnalisées
        et plan de progression généré par Gemini 2.5 Flash.
      </p>
      <div class="hero-stats">
        <span class="hero-stat">15 questions</span>
        <span class="hero-sep"></span>
        <span class="hero-stat">5 domaines évalués</span>
        <span class="hero-sep"></span>
        <span class="hero-stat">~5 minutes</span>
        <span class="hero-sep"></span>
        <span class="hero-stat">Gemini 2.5 Flash</span>
        <span class="hero-sep"></span>
        <span class="hero-stat">Export PDF inclus</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── CTA ───────────────────────────────────────────────────────────────────
cta_col, _ = st.columns([1, 3])
with cta_col:
    if st.button("Commencer l'évaluation", key="cta_start",
                 use_container_width=True, type="primary"):
        ui.switch_page_safe("pages/1_Introduction.py")

st.markdown("<br>", unsafe_allow_html=True)

# ── Feature cards ──────────────────────────────────────────────────────────
features = [
    ("Analyse Sémantique SBERT",
     "Vos expériences sont vectorisées par un modèle multilingue pour détecter "
     "vos compétences de façon objective."),
    ("5 Domaines Data & IA",
     "Scoring sur ML, NLP/IA Générative, Data Engineering, Visualisation et MLOps"
     "aligné sur le référentiel RNCP40875."),
    ("Gemini 2.5 Flash",
     "Interprétation personnalisée, plan d'actions sur 6 mois et bio LinkedIn "
     "générés par l'IA Google, avec cache intelligent."),
]
cols = st.columns(3)
for col, (title, desc) in zip(cols, features):
    with col:
        st.markdown(
            f"<div class='feature-card'>"
            f"<div class='feature-title'>{title}</div>"
            f"<div class='feature-desc'>{desc}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

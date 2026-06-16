from __future__ import annotations

import streamlit as st
from ui import components as ui

st.set_page_config(page_title="AISCA — Introduction", page_icon="🧭", layout="wide")

assets = ui.load_assets()
ui.inject_css()
ui.render_sidebar()
ui.ensure_state(assets["referentiel"])
ui.render_stepper("intro")

st.title("Comment fonctionne l'évaluation ?")
st.markdown("<br>", unsafe_allow_html=True)

left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    steps_info = [
        ("Auto-évaluation (5 Likert)",
         "Positionnez-vous de 1 (débutant) à 5 (expert) sur chacun des 5 domaines Data & IA."),
        ("Expériences (5 questions ouvertes)",
         "Décrivez vos projets et expériences. L'analyse sémantique SBERT détecte vos compétences "
         "à partir du vocabulaire technique utilisé."),
        ("Outils & Technologies (5 QCM)",
         "Sélectionnez les outils que vous avez réellement mis en pratique. "
         "Chaque outil alimente directement les compétences associées."),
        ("Analyse & Génération",
         "Le pipeline calcule vos scores, recommande les 3 métiers les plus adaptés, "
         "et génère un plan de progression + bio LinkedIn via Gemini 2.5 Flash."),
    ]
    for title, desc in steps_info:
        st.markdown(
            f"<div class='info-row'>"
            f"<div>"
            f"<div class='info-title'>{title}</div>"
            f"<div class='info-desc'>{desc}</div>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown(
        """
        <div class='card'>
          <h4>Conseil pour des résultats optimaux</h4>
          <p>Répondez précisément dans les questions ouvertes : l'analyse sémantique
          détecte vos compétences à partir du vocabulaire technique utilisé.</p>
          <p style='margin-top:10px'>Si vous n'avez pas d'expérience dans un domaine,
          cochez la case dédiée — ce domaine ne sera pas pénalisé.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class='card'>
          <h4>Données &amp; Confidentialité</h4>
          <p>Les embeddings SBERT et le scoring sont calculés entièrement sur votre machine.
          Seules les 3 requêtes Gemini (interprétation, plan, bio) transitent par l'API Google.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

nav_col, info_col = st.columns([1, 3])
with nav_col:
    if st.button("Démarrer l'évaluation", key="go_auto",
                 use_container_width=True, type="primary"):
        ui.mark_step_done("intro")
        ui.switch_page_safe("pages/2_Auto_evaluation.py")
with info_col:
    st.caption("Étape 1 / 6  ·  ~5 minutes  ·  15 questions")

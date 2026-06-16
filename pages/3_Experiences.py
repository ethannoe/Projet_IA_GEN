from __future__ import annotations

import streamlit as st
from ui import components as ui

st.set_page_config(page_title="AISCA — Expériences", page_icon="🧭", layout="wide")

assets = ui.load_assets()
referentiel = assets["referentiel"]
bloc_labels = assets["bloc_labels"]
ui.inject_css()
ui.render_sidebar()
ui.ensure_state(referentiel)
ui.render_stepper("xp")

st.title("Vos expériences")
st.markdown(
    "<p style='color:var(--text-3);margin-bottom:24px'>"
    "Ces descriptions sont analysées par SBERT pour détecter vos compétences sémantiquement. "
    "Mentionnez les <strong>outils</strong>, <strong>algorithmes</strong> et "
    "<strong>résultats concrets</strong> — plus vous êtes précis, meilleur est le scoring."
    "</p>",
    unsafe_allow_html=True,
)

for i, q in enumerate(referentiel.questions.ouvertes, 1):
    domain_ids = q.blocsLies or []
    domain = " · ".join(bloc_labels.get(b, b) for b in domain_ids[:2])
    st.markdown(
        f"<div class='question-card'>"
        f"<div class='q-header'>"
        f"<div class='q-number'>{i}</div>"
        f"<span class='q-domain'>{domain}</span>"
        f"</div>"
        f"<div class='q-text'>{q.texte}</div>",
        unsafe_allow_html=True,
    )
    ui.experience_area(q.id, q.texte)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

nav_prev, nav_next = st.columns([1, 1])
with nav_prev:
    if st.button("← Auto-évaluation", use_container_width=True):
        ui.switch_page_safe("pages/2_Auto_evaluation.py")
with nav_next:
    if st.button("Continuer →", use_container_width=True, type="primary"):
        ui.mark_step_done("xp")
        ui.switch_page_safe("pages/4_Competences.py")

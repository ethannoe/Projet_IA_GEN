from __future__ import annotations

import streamlit as st
from ui import components as ui

st.set_page_config(page_title="AISCA — Auto-évaluation", page_icon="🧭", layout="wide")

assets = ui.load_assets()
referentiel = assets["referentiel"]
bloc_labels = assets["bloc_labels"]
ui.inject_css()
ui.render_sidebar()
ui.ensure_state(referentiel)
ui.render_stepper("auto")

st.title("Auto-évaluation")
st.markdown(
    "<p style='color:var(--text-3);margin-bottom:24px'>"
    "Positionnez-vous honnêtement sur l'échelle <strong>1 — Débutant</strong> à "
    "<strong>5 — Expert</strong>. Ces réponses initialisent le scoring par domaine."
    "</p>",
    unsafe_allow_html=True,
)

for i, q in enumerate(referentiel.questions.likert, 1):
    domain = bloc_labels.get(q.bloc, q.bloc)
    st.markdown(
        f"<div class='question-card'>"
        f"<div class='q-header'>"
        f"<div class='q-number'>{i}</div>"
        f"<span class='q-domain'>{domain}</span>"
        f"</div>"
        f"<div class='q-text'>{q.texte}</div>",
        unsafe_allow_html=True,
    )
    ui.likert_row(q.id, q.texte)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

nav_prev, nav_next = st.columns([1, 1])
with nav_prev:
    if st.button("← Introduction", use_container_width=True):
        ui.switch_page_safe("pages/1_Introduction.py")
with nav_next:
    if st.button("Continuer →", use_container_width=True, type="primary"):
        ui.mark_step_done("auto")
        ui.switch_page_safe("pages/3_Experiences.py")

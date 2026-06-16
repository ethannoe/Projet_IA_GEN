from __future__ import annotations

import streamlit as st
from ui import components as ui

st.set_page_config(page_title="AISCA — Outils & Compétences", page_icon="🧭", layout="wide")

assets = ui.load_assets()
referentiel = assets["referentiel"]
bloc_labels = assets["bloc_labels"]
ui.inject_css()
ui.render_sidebar()
ui.ensure_state(referentiel)
ui.render_stepper("comp")

st.title("Outils & Technologies")
st.markdown(
    "<p style='color:var(--text-3);margin-bottom:24px'>"
    "Sélectionnez uniquement les outils que vous avez <strong>réellement utilisés</strong> en projet. "
    "Chaque sélection alimente directement les compétences associées dans le scoring."
    "</p>",
    unsafe_allow_html=True,
)

for i, q in enumerate(referentiel.questions.choixMultiples, 1):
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
    ui.multi_select(q.id, q.texte, q.options)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

nav_prev, nav_next = st.columns([1, 1])
with nav_prev:
    if st.button("← Expériences", use_container_width=True):
        ui.switch_page_safe("pages/3_Experiences.py")
with nav_next:
    if st.button("Lancer l'analyse →", use_container_width=True, type="primary"):
        ui.mark_step_done("comp")
        ui.switch_page_safe("pages/5_Analyse.py")

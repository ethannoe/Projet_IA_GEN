from __future__ import annotations

import streamlit as st
from ui import components as ui
from backend.genai_client import is_gemini_available, get_cache_stats

st.set_page_config(page_title="AISCA — Analyse", page_icon="🧭", layout="wide")

assets = ui.load_assets()
referentiel = assets["referentiel"]
ui.inject_css()
ui.render_sidebar()
ui.ensure_state(referentiel)
ui.render_stepper("analyse")

st.title("Lancer l'analyse")
st.markdown("<br>", unsafe_allow_html=True)

# ── Statut Gemini ─────────────────────────────────────────────────────────
gemini_ok = is_gemini_available()

if gemini_ok:
    cache_stats = get_cache_stats()
    st.markdown(
        f"<div class='status-card'>"
        f"<div class='status-dot online'></div>"
        f"<div>"
        f"<div class='status-title'>Gemini 2.5 Flash activé</div>"
        f"<div class='status-sub'>"
        f"Interprétation, plan et bio générés par l'API Google · "
        f"Cache : {cache_stats['entries']} entrée(s) · {cache_stats['size_kb']} Ko"
        f"</div></div></div>",
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        "<div class='status-card'>"
        "<div class='status-dot offline'></div>"
        "<div>"
        "<div class='status-title'>Mode local (Flan-T5)</div>"
        "<div class='status-sub'>Plan et bio générés localement. "
        "Ajoutez GEMINI_API_KEY dans .env pour activer l'IA Google.</div>"
        "</div></div>",
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Ce qui va être calculé ────────────────────────────────────────────────
st.markdown("<div class='section-card'>", unsafe_allow_html=True)
st.subheader("Ce qui va être analysé")
steps_calc = [
    ("Embeddings SBERT",     "Vectorisation de vos réponses ouvertes avec le modèle multilingue MiniLM-L12."),
    ("Similarité cosinus",    "Scoring de chaque compétence par comparaison sémantique avec le référentiel."),
    ("Recommandations",       "Classement des 5 métiers Data & IA selon votre couverture de compétences."),
    ("Génération Gemini",    "Interprétation personnalisée, plan 6 mois et bio LinkedIn via l'IA."),
]
for title, desc in steps_calc:
    st.markdown(
        f"<div class='info-row'>"
        f"<div><div class='info-title'>{title}</div>"
        f"<div class='info-desc'>{desc}</div></div></div>",
        unsafe_allow_html=True,
    )
st.markdown("</div>", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── CTA ───────────────────────────────────────────────────────────────────
cta_col, _ = st.columns([1, 2])
with cta_col:
    if st.button("Analyser mon profil", type="primary", use_container_width=True):
        result = ui.analyze_and_store(referentiel)
        ui.mark_step_done("analyse")
        ui.mark_step_done("resultats")
        provider = "Gemini 2.5 Flash" if gemini_ok else "Flan-T5 local"
        st.success(f"Analyse terminée via **{provider}**. Consultez vos résultats !")
        ui.switch_page_safe("pages/6_Resultats.py")

st.caption("Vous pouvez revenir aux étapes précédentes pour ajuster vos réponses avant de lancer.")

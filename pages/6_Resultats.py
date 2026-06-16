from __future__ import annotations

import streamlit as st
from ui import components as ui

st.set_page_config(page_title="AISCA — Résultats", page_icon="🧭", layout="wide")

assets = ui.load_assets()
referentiel  = assets["referentiel"]
comp_labels  = assets["comp_labels"]
bloc_labels  = assets["bloc_labels"]
comp_emb     = assets["competence_embeddings"]
ui.inject_css()
ui.render_sidebar()
ui.ensure_state(referentiel)
ui.render_stepper("resultats")

result    = st.session_state.get("analysis_result")
responses = st.session_state.get("analysis_responses")

if result is None or responses is None:
    st.markdown(
        "<div class='section-card' style='text-align:center;padding:48px'>"
        "<h3 style='color:var(--text);margin-bottom:12px'>Aucune analyse disponible</h3>"
        "<p>Complétez le questionnaire et lancez l'analyse depuis l'étape 5.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    if st.button("Aller à l'analyse", use_container_width=False, type="primary"):
        ui.switch_page_safe("pages/5_Analyse.py")
    st.stop()

st.title("Résultats de l'analyse")
st.markdown("<br>", unsafe_allow_html=True)

# ── KPI Row ───────────────────────────────────────────────────────────────
ui.show_kpi_row(result, bloc_labels)

st.markdown("<br>", unsafe_allow_html=True)

# ── Radar + Profil summary ────────────────────────────────────────────────
col_radar, col_commentary = st.columns([1, 1], gap="large")

with col_radar:
    st.markdown("<div class='section-card radar-col-card'>", unsafe_allow_html=True)
    st.subheader("Radar des domaines")
    ui.show_bloc_radar(result, bloc_labels)
    st.markdown("</div>", unsafe_allow_html=True)

with col_commentary:
    st.markdown("<div class='section-card radar-col-card'>", unsafe_allow_html=True)

    # Score global
    score_pct = result.scoreGlobal * 100
    color = "#10B981" if score_pct >= 60 else "#F59E0B" if score_pct >= 35 else "#EF4444"
    st.markdown(
        f"<div style='font-size:3rem;font-weight:800;color:{color};"
        f"letter-spacing:-0.04em;line-height:1'>{score_pct:.1f}%</div>"
        f"<div style='color:var(--text-muted);font-size:0.875rem;"
        f"margin-top:6px;margin-bottom:18px'>Score global</div>",
        unsafe_allow_html=True,
    )

    # Compétences fortes / à développer
    c1, c2 = st.columns(2, gap="small")
    with c1:
        st.markdown("**Points forts**")
        for c in result.competencesFortes[:4]:
            st.markdown(
                f"<div style='font-size:0.82rem;color:var(--text);padding:3px 0;"
                f"display:flex;align-items:center;gap:6px'>"
                f"<span style='color:#10B981;font-weight:700'>✓</span>{c}</div>",
                unsafe_allow_html=True,
            )
    with c2:
        st.markdown("**À développer**")
        for c in result.competencesFaibles[:4]:
            st.markdown(
                f"<div style='font-size:0.82rem;color:var(--text);padding:3px 0;"
                f"display:flex;align-items:center;gap:6px'>"
                f"<span style='color:#F59E0B;font-weight:700'>△</span>{c}</div>",
                unsafe_allow_html=True,
            )

    # Analyse Gemini (si disponible)
    st.markdown(
        "<hr style='border:none;border-top:1px solid var(--border);margin:18px 0 14px'>",
        unsafe_allow_html=True,
    )
    if result.analysisCommentary:
        ui.show_analysis_commentary(result)
    else:
        st.markdown(
            "<div style='color:var(--text-muted);font-size:0.82rem'>"
            "Contenu non disponible — quota Gemini atteint, relancez l'analyse demain.</div>",
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Job Recommendations ───────────────────────────────────────────────────
st.markdown("<div class='section-card'>", unsafe_allow_html=True)
ui.show_recommendations(result, comp_labels)
st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Competence detail (collapsible) ───────────────────────────────────────
with st.expander("Détail des scores par compétence", expanded=False):
    ui.show_competence_table(result, bloc_labels, comp_labels)

st.markdown("<br>", unsafe_allow_html=True)

_quota_msg = (
    "<div style='color:var(--text-muted);font-size:0.85rem;padding:12px 0'>"
    "Contenu non disponible — quota Gemini atteint, relancez l'analyse demain.</div>"
)

# ── Plan + Bio ────────────────────────────────────────────────────────────
col_plan, col_bio = st.columns([3, 2], gap="large")

with col_plan:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Plan de progression")
    if result.planProgression:
        st.caption("Généré par Gemini 2.5 Flash")
        st.markdown(result.planProgression)
    else:
        st.markdown(_quota_msg, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_bio:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Bio LinkedIn")
    if result.bioProfessionnelle:
        st.caption("Généré par Gemini 2.5 Flash")
        st.markdown(result.bioProfessionnelle)
    else:
        st.markdown(_quota_msg, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── RAG context (collapsible) ─────────────────────────────────────────────
with st.expander("Contexte RAG — compétences sémantiquement proches", expanded=False):
    ui.show_context_snippets(responses, referentiel, comp_emb)

st.markdown("<br>", unsafe_allow_html=True)

# ── Navigation + Export ───────────────────────────────────────────────────
back_col, _ = st.columns([1, 3])
with back_col:
    if st.button("← Ajuster mes réponses", use_container_width=True):
        ui.switch_page_safe("pages/2_Auto_evaluation.py")

ui.render_export_section(result, responses, referentiel, comp_emb, bloc_labels, comp_labels)

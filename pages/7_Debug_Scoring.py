from __future__ import annotations

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from ui import components as ui

st.set_page_config(page_title="AISCA — Debug Scoring", page_icon="🔍", layout="wide")

assets = ui.load_assets()
ui.inject_css()
ui.render_sidebar()
ui.ensure_state(assets["referentiel"])

st.title("Debug & Transparence du Scoring")
st.markdown(
    "<p style='color:var(--text-3);margin-bottom:24px'>"
    "Le scoring est basé sur une <strong>analyse sémantique réelle</strong> "
    "(SBERT + similarité cosinus). Cette page prouve la transparence du système."
    "</p>",
    unsafe_allow_html=True,
)

if "analysis_result" not in st.session_state or "debug_info" not in st.session_state:
    st.markdown(
        "<div class='section-card' style='text-align:center;padding:48px'>"
        "<h3 style='color:var(--text);margin-bottom:12px'>Aucune analyse disponible</h3>"
        "<p>Complétez le questionnaire et lancez l'analyse depuis l'étape 5.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    if st.button("Aller à l'analyse", type="primary"):
        ui.switch_page_safe("pages/5_Analyse.py")
    st.stop()

debug_info = st.session_state.debug_info
result     = st.session_state.analysis_result
calib      = debug_info.calibration_stats

# ── Calibration stats ─────────────────────────────────────────────────────
st.markdown("<div class='section-card'>", unsafe_allow_html=True)
st.subheader("Statistiques de Calibration")
st.markdown(
    "La calibration transforme les similarités SBERT brutes (0.2–0.4) "
    "en scores interprétables. Méthode : **percentile non-fictif** sur vos réponses.",
)

c1, c2, c3, c4 = st.columns(4)
with c1: st.metric("Méthode", calib.method.upper())
with c2: st.metric("P50 médiane", f"{calib.p50:.3f}")
with c3: st.metric("P90 seuil haut", f"{calib.p90:.3f}")
with c4: st.metric("Échantillons", calib.n_samples)

c5, c6 = st.columns(2)
with c5: st.metric("Moyenne brute", f"{calib.mean:.3f}")
with c6: st.metric("Écart-type", f"{calib.std:.3f}")

st.info(
    f"P50 ({calib.p50:.3f}) → baseline 0% · "
    f"P90 ({calib.p90:.3f}) → seuil 100% · "
    f"Transformation monotone : la similarité brute et le score calibré varient dans le même sens."
)
st.markdown("</div>", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Top evidences ─────────────────────────────────────────────────────────
st.markdown("<div class='section-card'>", unsafe_allow_html=True)
st.subheader("Meilleures Preuves par Compétence")
st.markdown(
    "Correspondances entre vos réponses ouvertes et les compétences du référentiel.",
)

if not debug_info.top_evidences:
    st.info("Aucune preuve disponible (questions ouvertes vides ou trop courtes).")
else:
    for i, ev in enumerate(debug_info.top_evidences[:10], 1):
        with st.expander(
            f"#{i} — {ev.competence_name} ({ev.competence_id}) — {ev.calibrated_score:.1%}",
            expanded=(i <= 2),
        ):
            ca, cb = st.columns([3, 2])
            with ca:
                st.markdown("**Extrait de votre réponse :**")
                st.markdown(
                    f"<div class='rag-item' style='font-style:italic'>"
                    f"{ev.evidence_text[:300]}{'…' if len(ev.evidence_text) > 300 else ''}"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with cb:
                st.metric("Similarité brute", f"{ev.raw_score:.3f}")
                st.metric("Score calibré", f"{ev.calibrated_score:.1%}")
                st.progress(ev.calibrated_score)

st.markdown("</div>", unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

# ── Score distribution chart ──────────────────────────────────────────────
if result.blocsScores:
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Distribution des Scores")

    all_comp = {}
    for bloc in result.blocsScores:
        all_comp.update(bloc.competenceScores)

    top_15 = sorted(all_comp.items(), key=lambda x: x[1], reverse=True)[:15]
    ids   = [c[0] for c in top_15]
    calib_scores = [c[1] for c in top_15]
    raw_scores   = [debug_info.raw_scores_distribution.get(cid, 0.0) for cid in ids]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Score brut (SBERT)", x=ids, y=raw_scores,
                         marker_color="rgba(148,163,184,0.6)"))
    fig.add_trace(go.Bar(name="Score calibré", x=ids, y=calib_scores,
                         marker_color="#2563EB"))
    fig.update_layout(
        barmode="group", height=380,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(t=10, b=60, l=40, r=20),
        xaxis=dict(tickfont=dict(color="#64748B", size=11), title=None, gridcolor="#F1F5F9"),
        yaxis=dict(tickfont=dict(color="#64748B", size=11), title=None, gridcolor="#F1F5F9",
                   zeroline=False, tickformat=".0%"),
        legend=dict(font=dict(color="#334155", size=11)),
        bargap=0.2,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.success(
        "La calibration amplifie les différences entre compétences maîtrisées et non maîtrisées, "
        "rendant le scoring plus discriminant sans inventer de données."
    )
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

# ── Config ────────────────────────────────────────────────────────────────
st.markdown("<div class='section-card'>", unsafe_allow_html=True)
st.subheader("Configuration Active du Scoring")

from backend.scoring_config import (
    CALIBRATION_METHOD, PERCENTILE_LOW, PERCENTILE_HIGH,
    COMPETENCE_AGGREGATION_STRATEGY, BLOC_AGGREGATION_STRATEGY,
    BLOC_TOP_K, WEIGHTS,
)
config_df = pd.DataFrame({
    "Paramètre": [
        "Méthode calibration", "Percentile bas", "Percentile haut",
        "Agrégation compétence", "Agrégation bloc", "Top-K blocs",
        "Poids Likert", "Poids Ouvertes", "Poids QCM",
    ],
    "Valeur": [
        CALIBRATION_METHOD, f"P{PERCENTILE_LOW}", f"P{PERCENTILE_HIGH}",
        COMPETENCE_AGGREGATION_STRATEGY, BLOC_AGGREGATION_STRATEGY, str(BLOC_TOP_K),
        f"{WEIGHTS['likert']:.0%}", f"{WEIGHTS['open']:.0%}", f"{WEIGHTS['multi']:.0%}",
    ],
})
st.dataframe(config_df, use_container_width=True, hide_index=True)
st.markdown("</div>", unsafe_allow_html=True)

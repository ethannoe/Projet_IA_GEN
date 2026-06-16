from __future__ import annotations

import datetime as dt
import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.data_models import AnalysisResult, UserResponses, load_referentiel
from backend.pipeline import (
    build_competence_embeddings,
    canonical_competence_id,
    full_pipeline,
    retrieve_context,
)

SESSIONS_DIR = Path(__file__).resolve().parents[1] / "sessions"

CHART_COLORS = ["#2563EB", "#60A5FA", "#93C5FD", "#CBD5E1", "#334155"]

STEPS = [
    {"id": "intro",     "label": "Introduction",    "page": "pages/1_Introduction.py"},
    {"id": "auto",      "label": "Auto-éval.",      "page": "pages/2_Auto_evaluation.py"},
    {"id": "xp",        "label": "Expériences",     "page": "pages/3_Experiences.py"},
    {"id": "comp",      "label": "Outils",          "page": "pages/4_Competences.py"},
    {"id": "analyse",   "label": "Analyse",         "page": "pages/5_Analyse.py"},
    {"id": "resultats", "label": "Résultats",       "page": "pages/6_Resultats.py"},
]


@st.cache_resource(show_spinner=False)
def load_assets():
    referentiel = load_referentiel()
    comp_emb = build_competence_embeddings(referentiel)
    comp_labels = {c.id: c.nom for b in referentiel.blocs for c in b.competences}
    comp_desc   = {c.id: c.description for b in referentiel.blocs for c in b.competences}
    bloc_labels = {b.id: b.nom for b in referentiel.blocs}
    question_by_id = {q.id: {"texte": q.texte, "type": "likert", "bloc": q.bloc}
                      for q in referentiel.questions.likert}
    question_by_id.update({q.id: {"texte": q.texte, "type": "ouverte",
                                   "bloc": (q.blocsLies[0] if q.blocsLies else "")}
                            for q in referentiel.questions.ouvertes})
    question_by_id.update({q.id: {"texte": q.texte, "type": "choix", "bloc": q.bloc}
                            for q in referentiel.questions.choixMultiples})
    return {
        "referentiel": referentiel,
        "competence_embeddings": comp_emb,
        "comp_labels": comp_labels,
        "comp_desc": comp_desc,
        "bloc_labels": bloc_labels,
        "question_by_id": question_by_id,
    }


def inject_css():
    css_path = Path(__file__).resolve().parent / "styles.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>",
                    unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
              <div class="sidebar-logo-mark">A</div>
              <div>
                <div class="sidebar-logo-name">AISCA</div>
                <div class="sidebar-logo-sub">Navigator Data &amp; IA</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="sidebar-footer">
              <div class="sidebar-footer-item">
                <div class="sidebar-avatar">R</div>
                <div>
                  <div class="sidebar-user-name">RNCP40875</div>
                  <div class="sidebar-user-role">Bloc 2 · Data &amp; IA</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def competence_label(comp_id: str, labels: Dict[str, str]) -> str:
    canonical = canonical_competence_id(comp_id)
    return labels.get(canonical, labels.get(comp_id, comp_id))


def bloc_label(bloc_id: str, bloc_labels: Dict[str, str], default: str | None = None) -> str:
    return bloc_labels.get(bloc_id, default or bloc_id)


def ensure_state(referentiel):
    if "responses" not in st.session_state:
        st.session_state["responses"] = {"likert": {}, "ouvertes": {}, "choixMultiples": {}}
    resp = st.session_state["responses"]
    for q in referentiel.questions.likert:
        resp["likert"].setdefault(q.id, 3)
    for q in referentiel.questions.ouvertes:
        resp["ouvertes"].setdefault(q.id, "")
    for q in referentiel.questions.choixMultiples:
        resp["choixMultiples"].setdefault(q.id, [])
    st.session_state["responses"] = resp
    st.session_state.setdefault("completed_steps", [])


def user_responses_from_state() -> UserResponses:
    resp = st.session_state.get("responses",
                                {"likert": {}, "ouvertes": {}, "choixMultiples": {}})
    return UserResponses(
        likert={k: int(v) for k, v in resp.get("likert", {}).items()},
        ouvertes={k: v for k, v in resp.get("ouvertes", {}).items()},
        choixMultiples={k: list(v) for k, v in resp.get("choixMultiples", {}).items()},
        timestamp=dt.datetime.now(dt.timezone.utc).isoformat(),
    )


def mark_step_done(step_id: str):
    completed = set(st.session_state.get("completed_steps", []))
    completed.add(step_id)
    st.session_state["completed_steps"] = list(completed)


def switch_page_safe(target: str):
    try:
        st.switch_page(target)
    except Exception:
        st.info(f"Ouvrez la page : {target}")


def render_stepper(current_step: str):
    completed = set(st.session_state.get("completed_steps", []))
    items = []
    for i, step in enumerate(STEPS):
        if step["id"] in completed and step["id"] != current_step:
            status = "done"
        elif step["id"] == current_step:
            status = "active"
        else:
            status = ""
        cls = f"step-item {status}".strip()
        items.append(
            f"<div class='{cls}'><span class='step-dot'></span><span>{step['label']}</span></div>"
        )
        if i < len(STEPS) - 1:
            items.append("<div class='step-conn'></div>")
    st.markdown(
        f"<div class='stepper-wrap'><div class='stepper'>{''.join(items)}</div></div>",
        unsafe_allow_html=True,
    )


def likert_row(question_id: str, label: str, helper: str | None = None):
    st.markdown(f"**{label}**")
    if helper:
        st.markdown(f"<div class='helper'>{helper}</div>", unsafe_allow_html=True)
    current = st.session_state["responses"]["likert"].get(question_id, 3)
    value = st.radio(
        label, options=[1, 2, 3, 4, 5],
        index=max(min(current, 5), 1) - 1,
        key=f"likert_{question_id}",
        horizontal=True,
        label_visibility="collapsed",
        format_func=lambda x: {
            1: "1 — Débutant", 2: "2 — Novice", 3: "3 — Intermédiaire",
            4: "4 — Avancé",   5: "5 — Expert",
        }[x],
    )
    st.session_state["responses"]["likert"][question_id] = int(value)


def experience_area(question_id: str, label: str, placeholder: str | None = None):
    no_xp = st.checkbox(
        "Pas d'expérience dans ce domaine",
        key=f"no_xp_{question_id}",
    )
    if no_xp:
        st.session_state["responses"]["ouvertes"][question_id] = ""
        st.markdown(
            "<div class='helper'>Ce domaine ne sera pas pénalisé dans le scoring.</div>",
            unsafe_allow_html=True,
        )
        return
    value = st.text_area(
        label,
        key=f"open_{question_id}",
        value=st.session_state["responses"]["ouvertes"].get(question_id, ""),
        height=130,
        placeholder=placeholder or "Décrivez vos projets, outils utilisés, résultats obtenus…",
        label_visibility="collapsed",
    )
    st.session_state["responses"]["ouvertes"][question_id] = value
    wc = len(value.split())
    if wc > 0:
        color = "var(--blue)" if wc >= 15 else "var(--text-muted)"
        st.markdown(
            f"<div class='helper' style='color:{color}'>{wc} mot{'s' if wc > 1 else ''}</div>",
            unsafe_allow_html=True,
        )


def multi_select(question_id: str, label: str, options: List[str]):
    selected = st.multiselect(
        label, options,
        key=f"multi_{question_id}",
        default=st.session_state["responses"]["choixMultiples"].get(question_id, []),
        label_visibility="collapsed",
    )
    st.session_state["responses"]["choixMultiples"][question_id] = selected


# ── Charts ─────────────────────────────────────────────────────────────────

def show_bloc_radar(result: AnalysisResult, bloc_labels: Dict[str, str]):
    if not result.blocsScores:
        return
    df = pd.DataFrame({
        "Domaine": [bloc_label(b.blocId, bloc_labels, b.blocNom) for b in result.blocsScores],
        "Score":   [b.score for b in result.blocsScores],
    })
    fig = px.line_polar(df, r="Score", theta="Domaine", line_close=True, range_r=[0, 1])
    fig.update_traces(fill="toself", line_color="#2563EB",
                      fillcolor="rgba(37,99,235,0.10)", line_width=2)
    fig.update_layout(
        polar=dict(
            bgcolor="white",
            radialaxis=dict(showline=True, linewidth=1, linecolor="#E2E8F0",
                            gridcolor="#F1F5F9", tickfont=dict(color="#94A3B8", size=10),
                            tickformat=".0%"),
            angularaxis=dict(tickfont=dict(color="#334155", size=11)),
        ),
        showlegend=False,
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=55, r=55, t=30, b=30),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def show_competence_table(result: AnalysisResult, bloc_labels: Dict[str, str],
                          comp_labels: Dict[str, str]):
    records = []
    for bloc in result.blocsScores:
        for comp, score in bloc.competenceScores.items():
            records.append({
                "Domaine":    bloc_label(bloc.blocId, bloc_labels, bloc.blocNom),
                "Compétence": competence_label(comp, comp_labels),
                "Score":      round(score, 3),
            })
    if not records:
        st.info("Aucun score disponible.")
        return
    df = (pd.DataFrame(records)
          .groupby(["Domaine", "Compétence"], as_index=False)["Score"].mean()
          .sort_values("Score", ascending=False))
    fig = px.bar(df, x="Score", y="Compétence", color="Domaine",
                 orientation="h", range_x=[0, 1], color_discrete_sequence=CHART_COLORS)
    fig.update_layout(
        height=max(340, len(df) * 28), paper_bgcolor="white", plot_bgcolor="white",
        bargap=0.28, margin=dict(l=10, r=20, t=10, b=30),
        xaxis=dict(tickformat=".0%", tickfont=dict(color="#94A3B8", size=11),
                   title=None, gridcolor="#F1F5F9", zeroline=False),
        yaxis=dict(tickfont=dict(color="#334155", size=11), title=None),
        legend=dict(font=dict(color="#334155", size=11), title_text=""),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def show_recommendations(result: AnalysisResult, comp_labels: Dict[str, str]):
    st.subheader("Top 3 métiers recommandés")
    if not result.recommandations:
        st.info("Aucune recommandation disponible.")
        return
    compat_cfg = {
        "excellente": ("#10B981", "badge-success"),
        "bonne":      ("#F59E0B", "badge-warning"),
        "moyenne":    ("#64748B", "badge-neutral"),
        "faible":     ("#EF4444", "badge-error"),
    }
    cols = st.columns(len(result.recommandations))
    for i, (col, rec) in enumerate(zip(cols, result.recommandations), 1):
        color, badge_cls = compat_cfg.get(rec.compatibilite, ("#64748B", "badge-neutral"))
        missing = [competence_label(c, comp_labels) for c in rec.competencesManquantes[:2]]
        missing_html = (
            f"<div class='job-missing'>A développer&nbsp;: {', '.join(missing)}</div>"
            if missing else ""
        )
        with col:
            st.markdown(
                f"<div class='job-card'>"
                f"<div class='job-rank'>{i}</div>"
                f"<div class='job-title'>{rec.metier.titre}</div>"
                f"<div class='job-desc'>{rec.metier.description[:110]}…</div>"
                f"<div class='job-score' style='color:{color}'>{rec.score*100:.1f}%</div>"
                f"<span class='badge {badge_cls}'>{rec.compatibilite}</span>"
                f"{missing_html}</div>",
                unsafe_allow_html=True,
            )


def show_kpi_row(result: AnalysisResult, bloc_labels: Dict[str, str]):
    score_pct = result.scoreGlobal * 100
    s_col = "#10B981" if score_pct >= 60 else "#F59E0B" if score_pct >= 35 else "#EF4444"
    top_job = result.recommandations[0].metier.titre if result.recommandations else "—"
    top_compat = result.recommandations[0].compatibilite if result.recommandations else ""
    c_map = {"excellente": "#10B981", "bonne": "#F59E0B", "moyenne": "#64748B", "faible": "#EF4444"}
    top_bloc = max(result.blocsScores, key=lambda b: b.score) if result.blocsScores else None
    b_name = bloc_label(top_bloc.blocId, bloc_labels, top_bloc.blocNom).split(" ")[0] if top_bloc else "—"
    b_score = top_bloc.score * 100 if top_bloc else 0
    n = len(result.competencesFortes)
    job_bar = result.recommandations[0].score * 100 if result.recommandations else 0

    kpis = [
        ("Score global",    f"{score_pct:.1f}%", "sur 15 questions",         s_col,                     score_pct),
        ("Métier #1",       top_job,             f"Compatibilité {top_compat}", c_map.get(top_compat, "#64748B"), job_bar),
        ("Domaine dominant", b_name,             f"Score {b_score:.0f}%",     "#2563EB",                 b_score),
        ("Points forts",    str(n),              "compétences maîtrisées",   "#10B981" if n >= 3 else "#F59E0B", min(n * 20, 100)),
    ]
    for col, (lbl, val, sub, color, bar) in zip(st.columns(4), kpis):
        with col:
            st.markdown(
                f"<div class='kpi-card'>"
                f"<span class='kpi-label'>{lbl}</span>"
                f"<span class='kpi-value' style='color:{color}'>{val}</span>"
                f"<span class='kpi-sub'>{sub}</span>"
                f"<div class='kpi-bar' style='background:var(--border)'>"
                f"<div style='height:3px;width:{min(bar,100):.0f}%;background:{color};border-radius:99px'></div>"
                f"</div></div>",
                unsafe_allow_html=True,
            )


def show_analysis_commentary(result: AnalysisResult):
    if not result.analysisCommentary:
        return
    st.markdown(
        f"<div class='commentary-block'>"
        f"<div class='gemini-label'>Analyse Gemini 2.5 Flash</div>"
        f"{result.analysisCommentary}</div>",
        unsafe_allow_html=True,
    )


def show_generation(result: AnalysisResult):
    from backend.genai_client import is_gemini_available  # noqa: PLC0415
    provider = "Gemini 2.5 Flash" if is_gemini_available() else "Flan-T5 (local)"
    st.subheader("Plan de progression")
    st.caption(f"Généré par {provider}")
    st.markdown(result.planProgression or "_Plan non généré._")
    st.divider()
    st.subheader("Bio professionnelle LinkedIn")
    st.markdown(result.bioProfessionnelle or "_Bio non générée._")


def show_context_snippets(responses: UserResponses, referentiel, comp_embeddings):
    snippets = retrieve_context(list(responses.ouvertes.values()), referentiel, comp_embeddings)
    if not snippets:
        st.info("Aucun contexte sémantique disponible.")
        return
    parts = []
    for text, sim in snippets:
        pct = int(sim * 100)
        parts.append(
            f"<div class='rag-item'><div>{text}</div>"
            f"<div class='rag-meter'>"
            f"<span style='width:{pct}%'></span>"
            f"<span class='rag-pct'>{pct}%</span>"
            f"</div></div>"
        )
    st.markdown("".join(parts), unsafe_allow_html=True)


# ── PDF ────────────────────────────────────────────────────────────────────

def _clean_pdf(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    for m in ["**", "*", "##", "# "]:
        text = text.replace(m, "")
    for ch, r in {"•": "-", "–": "-", "—": "-", "'": "'", "‘": "'", "’": "'",
                  "“": '"', "”": '"', "…": "...", " ": " ",
                  "−": "-", "′": "'", "‒": "-"}.items():
        text = text.replace(ch, r)
    out = []
    for ch in text:
        try:
            ch.encode("latin-1"); out.append(ch)
        except UnicodeEncodeError:
            out.append("?")
    return "".join(out).strip()


def build_pdf_report(result: AnalysisResult, bloc_labels: Dict[str, str],
                     comp_labels: Dict[str, str]) -> bytes:
    from fpdf import FPDF  # noqa: PLC0415
    import io as _io  # noqa: PLC0415

    L, R = 20, 20
    pdf = FPDF(); pdf.set_auto_page_break(auto=True, margin=22)
    pdf.add_page(); pdf.set_left_margin(L); pdf.set_right_margin(R); W = pdf.epw
    BL=(37,99,235); DK=(15,23,42); G7=(51,65,85); G5=(100,116,139)
    BD=(226,232,240); GR=(16,185,129); AM=(245,158,11); RD=(239,68,68)

    def sep():
        pdf.set_draw_color(*BD); pdf.line(L, pdf.get_y(), L+W, pdf.get_y()); pdf.ln(4)

    def sec(t):
        pdf.ln(4); sep(); pdf.set_font("Helvetica","B",8.5); pdf.set_text_color(*G5)
        pdf.cell(W,5,_clean_pdf(t.upper()),new_x="LMARGIN",new_y="NEXT"); pdf.ln(3); pdf.set_text_color(*DK)

    def body(t, sz=9, col=None):
        pdf.set_font("Helvetica","",sz); pdf.set_text_color(*(col or G7))
        pdf.multi_cell(W,5.2,_clean_pdf(t)); pdf.set_text_color(*DK)

    def insert_chart(fig, height_px=400):
        try:
            img = fig.to_image(format="png", width=1200, height=height_px, scale=2)
            pdf.image(_io.BytesIO(img), x=L, w=W)
            pdf.ln(3)
        except Exception:
            pass

    # ── Header ───────────────────────────────────────────────────────
    pdf.set_font("Helvetica","B",22); pdf.set_text_color(*DK)
    pdf.cell(W-30,14,"AISCA",new_x="RIGHT")
    pdf.set_font("Helvetica","",9); pdf.set_text_color(*G5)
    pdf.cell(30,14,dt.datetime.now().strftime("%d/%m/%Y"),align="R",new_x="LMARGIN",new_y="NEXT")
    pdf.cell(W,5,"Rapport de Competences Data & IA",new_x="LMARGIN",new_y="NEXT")
    pdf.ln(4)
    pdf.set_font("Helvetica","B",36); pdf.set_text_color(*BL)
    pdf.cell(W,18,f"{result.scoreGlobal*100:.1f}%",new_x="LMARGIN",new_y="NEXT")
    pdf.set_font("Helvetica","",9); pdf.set_text_color(*G5)
    pdf.cell(W,5,"Score global AISCA",new_x="LMARGIN",new_y="NEXT")

    # ── KPI boxes ────────────────────────────────────────────────────
    score_pct = result.scoreGlobal * 100
    s_col = GR if score_pct >= 60 else AM if score_pct >= 35 else RD
    top_job  = _clean_pdf(result.recommandations[0].metier.titre[:22]) if result.recommandations else "—"
    top_compat = result.recommandations[0].compatibilite if result.recommandations else ""
    c_compat = {"excellente": GR, "bonne": AM, "moyenne": G5, "faible": RD}.get(top_compat, G5)
    top_bloc = max(result.blocsScores, key=lambda b: b.score) if result.blocsScores else None
    b_name   = _clean_pdf(bloc_labels.get(top_bloc.blocId, top_bloc.blocNom)[:18]) if top_bloc else "—"
    n_strong = len(result.competencesFortes)

    kpis = [
        ("Score global",    f"{score_pct:.1f}%",        s_col),
        ("Metier #1",       top_job,                    DK),
        ("Domaine dominant",b_name,                     tuple(BL)),
        ("Points forts",    f"{n_strong} competences",  GR),
    ]
    pdf.ln(5)
    box_w = (W - 3 * 3) / 4
    x0 = L
    y0 = pdf.get_y()
    for lbl, val, col in kpis:
        pdf.set_fill_color(245,248,255); pdf.set_draw_color(*BD)
        pdf.rect(x0, y0, box_w, 15, "DF")
        pdf.set_xy(x0+2, y0+2)
        pdf.set_font("Helvetica","",6.5); pdf.set_text_color(*G5)
        pdf.cell(box_w-4, 3.5, lbl.upper())
        pdf.set_xy(x0+2, y0+6.5)
        pdf.set_font("Helvetica","B",8.5); pdf.set_text_color(*col)
        pdf.cell(box_w-4, 5, val)
        x0 += box_w + 3
    pdf.set_y(y0 + 20)

    # ── Gemini commentary ─────────────────────────────────────────────
    if result.analysisCommentary:
        sec("Interpretation — Gemini 2.5 Flash")
        body(result.analysisCommentary)

    # ── Radar chart ───────────────────────────────────────────────────
    if result.blocsScores:
        sec("Profil radar par domaine")
        labels = [bloc_labels.get(b.blocId, b.blocNom) for b in result.blocsScores]
        scores = [b.score for b in result.blocsScores]
        fig_radar = go.Figure(go.Scatterpolar(
            r=scores + [scores[0]], theta=labels + [labels[0]],
            fill="toself", line_color="#2563EB",
            fillcolor="rgba(37,99,235,0.12)", line_width=2.5,
            mode="lines+markers", marker=dict(color="#2563EB", size=6),
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="white",
                radialaxis=dict(range=[0,1], showline=True, linecolor="#E2E8F0",
                                gridcolor="#F1F5F9", tickfont=dict(color="#94A3B8",size=11),
                                tickformat=".0%"),
                angularaxis=dict(tickfont=dict(color="#334155",size=12)),
            ),
            showlegend=False, paper_bgcolor="white",
            margin=dict(l=80,r=80,t=40,b=40),
        )
        insert_chart(fig_radar, height_px=420)

    # ── Scores par domaine (texte) ────────────────────────────────────
    sec("Scores par domaine")
    for b in sorted(result.blocsScores, key=lambda b: b.score, reverse=True):
        pdf.set_font("Helvetica","",9); pdf.set_text_color(*G7)
        pdf.cell(W-20,6,f"  {_clean_pdf(bloc_labels.get(b.blocId,b.blocNom))}",new_x="RIGHT")
        pdf.set_font("Helvetica","B",9); pdf.set_text_color(*BL)
        pdf.cell(20,6,f"{b.score*100:.1f}%",align="R",new_x="LMARGIN",new_y="NEXT")
    pdf.set_text_color(*DK)

    # ── Competences bar chart ─────────────────────────────────────────
    records = []
    for bloc in result.blocsScores:
        for comp, score in bloc.competenceScores.items():
            records.append({
                "Competence": competence_label(comp, comp_labels),
                "Score":      round(score, 3),
                "Domaine":    bloc_labels.get(bloc.blocId, bloc.blocNom),
            })
    if records:
        sec("Detail des competences")
        df_c = (pd.DataFrame(records)
                .groupby(["Domaine","Competence"], as_index=False)["Score"].mean()
                .sort_values("Score", ascending=True).tail(15))
        fig_bar = px.bar(df_c, x="Score", y="Competence", color="Domaine",
                         orientation="h", range_x=[0,1],
                         color_discrete_sequence=CHART_COLORS)
        fig_bar.update_layout(
            height=max(320, len(df_c)*22),
            paper_bgcolor="white", plot_bgcolor="white",
            bargap=0.28, margin=dict(l=10,r=20,t=10,b=30),
            xaxis=dict(tickformat=".0%", tickfont=dict(color="#94A3B8",size=11),
                       title=None, gridcolor="#F1F5F9", zeroline=False),
            yaxis=dict(tickfont=dict(color="#334155",size=11), title=None),
            legend=dict(font=dict(color="#334155",size=11), title_text=""),
        )
        insert_chart(fig_bar, height_px=max(320, len(df_c)*22))

    # ── Top 3 métiers ─────────────────────────────────────────────────
    sec("Top 3 metiers recommandes")
    ccm = {"excellente":GR,"bonne":AM,"moyenne":(100,116,139),"faible":RD}
    for i, rec in enumerate(result.recommandations, 1):
        cc = ccm.get(rec.compatibilite,(100,116,139))
        pdf.set_font("Helvetica","B",10); pdf.set_text_color(*DK)
        pdf.cell(W-30,7,f"  {i}. {_clean_pdf(rec.metier.titre)}",new_x="RIGHT")
        pdf.set_font("Helvetica","",9); pdf.set_text_color(*cc)
        pdf.cell(30,7,f"{rec.score*100:.1f}%",align="R",new_x="LMARGIN",new_y="NEXT")
        pdf.set_font("Helvetica","",8); pdf.set_text_color(*G5)
        pdf.multi_cell(W,4.5,f"     {_clean_pdf(rec.metier.description)}")
        if rec.competencesManquantes:
            miss = [comp_labels.get(c,c) for c in rec.competencesManquantes[:3]]
            pdf.set_font("Helvetica","I",8); pdf.set_text_color(*RD)
            pdf.cell(W,4.5,f"     A renforcer : {_clean_pdf(', '.join(miss))}",new_x="LMARGIN",new_y="NEXT")
        pdf.ln(2)
    pdf.set_text_color(*DK)

    if result.competencesFortes:
        sec("Competences fortes")
        body("  " + ", ".join(result.competencesFortes), col=GR)
    if result.competencesFaibles:
        sec("Axes de progression")
        body("  " + ", ".join(result.competencesFaibles), col=AM)
    if result.planProgression:
        sec("Plan de progression (6 mois)")
        body(result.planProgression, sz=8.5)
    if result.bioProfessionnelle:
        sec("Bio professionnelle LinkedIn")
        body(result.bioProfessionnelle)

    return bytes(pdf.output())


# ── Export ─────────────────────────────────────────────────────────────────

def render_export_section(result: AnalysisResult, responses: UserResponses,
                          referentiel, comp_embeddings, bloc_labels, comp_labels):
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.subheader("Télécharger le rapport")
    try:
        pdf_bytes = build_pdf_report(result, bloc_labels, comp_labels)
        c1, c2 = st.columns([1, 2])
        with c1:
            st.download_button("Rapport PDF complet", data=pdf_bytes,
                               file_name=f"aisca_{ts}.pdf", mime="application/pdf",
                               use_container_width=True, type="primary")
        with c2:
            st.caption("Score · Analyse Gemini · Top 3 métiers · Plan 6 mois · Bio LinkedIn")
    except Exception as exc:
        st.error(f"Erreur PDF : {exc}")
        import traceback; st.code(traceback.format_exc())
    st.caption("Session sauvegardée automatiquement dans `sessions/`.")
    st.markdown("</div>", unsafe_allow_html=True)


# ── Persistence ────────────────────────────────────────────────────────────

def save_responses_to_json(responses: UserResponses, result: AnalysisResult) -> None:
    try:
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        (SESSIONS_DIR / f"session_{ts}.json").write_text(
            json.dumps({
                "timestamp": responses.timestamp, "session_id": ts,
                "responses": {"likert": responses.likert, "ouvertes": responses.ouvertes,
                              "choixMultiples": responses.choixMultiples},
                "analysis_summary": {
                    "scoreGlobal": round(result.scoreGlobal, 4),
                    "top_metier": result.recommandations[0].metier.titre if result.recommandations else None,
                    "competencesFortes": result.competencesFortes,
                    "competencesFaibles": result.competencesFaibles,
                },
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def analyze_and_store(referentiel):
    responses = user_responses_from_state()
    with st.spinner("Analyse sémantique en cours…"):
        result, debug_info = full_pipeline(responses, referentiel)
    st.session_state["analysis_result"]    = result
    st.session_state["debug_info"]         = debug_info
    st.session_state["analysis_responses"] = responses
    save_responses_to_json(responses, result)
    return result

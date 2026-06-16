"""
Pipeline NLP/RAG local pour AISCA.

Objectifs couverts (RNCP40875 – Bloc 2):
- Prétraitement texte, embeddings SBERT locaux, similarité cosinus
- Scoring compétences/blocs, recommandations métiers (Top 3)
- Génération locale (Flan-T5) pour plan de progression & bio
- RAG minimaliste sur référentiel de compétences
- Caching des embeddings pour limiter les coûts CPU

Aucune API externe n'est utilisée. Les modèles Hugging Face sont chargés
localement (téléchargement initial possible, puis cache HF).
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
from joblib import dump, load
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .data_models import (
    AnalysisResult,
    BlocScore,
    Recommendation,
    Referentiel,
    UserResponses,
    load_referentiel,
)
from .scoring_engine import (
    score_open_questions_calibrated,
    aggregate_competence_scores_advanced,
    compute_bloc_scores_advanced,
    ScoringDebugInfo,
    CompetenceEvidence,
    CalibrationStats,
)
from .scoring_config import MIN_TEXT_LENGTH


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Modèles open-source et légers (CPU friendly)
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_GEN_MODEL = "google/flan-t5-small"

CACHE_DIR = Path.home() / ".cache" / "aisca"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Groupes de compétences très proches à fusionner pour le scoring/affichage
# (évite la sur-représentation de compétences quasi identiques en NLP)
SIMILAR_COMPETENCE_GROUPS: Dict[str, List[str]] = {}

# -------------------------------------------------------
# Mapping questions -> compétences (désambiguisé)
# Chaque question/option pointe vers 1-2 compétences maximum pour éviter
# les gonflements transverses et mieux différencier les métiers.
# -------------------------------------------------------
LIKERT_COMP_MAPPING: Dict[str, List[str]] = {
    "Q_L1": ["C01", "C02"],  # Python ML → B1
    "Q_L2": ["C06", "C07"],  # NLP/LLM → B2
    "Q_L3": ["C09", "C10"],  # SQL/ETL → B3
    "Q_L4": ["C13", "C14"],  # Viz/EDA → B4
    "Q_L5": ["C17", "C18"],  # MLOps/Deploy → B5
}

# QCM: mapping par option (1 à 2 compétences max) — 1 QCM par bloc
MULTI_OPTION_MAPPING: Dict[str, Dict[str, List[str]]] = {
    "Q_C1": {  # B1 — ML/DL
        "scikit-learn": ["C02"],
        "PyTorch": ["C03"],
        "TensorFlow/Keras": ["C03"],
        "XGBoost/LightGBM": ["C02"],
    },
    "Q_C2": {  # B2 — NLP/LLM
        "Hugging Face Transformers": ["C06", "C07"],
        "LangChain": ["C08"],
        "OpenAI API": ["C07"],
        "Ollama (local)": ["C07"],
    },
    "Q_C3": {  # B3 — Data Engineering
        "Apache Spark": ["C12"],
        "Airflow / Prefect": ["C10"],
        "dbt": ["C09"],
        "Kafka / Flink": ["C12"],
    },
    "Q_C4": {  # B4 — Visualisation
        "Plotly / Dash": ["C13", "C16"],
        "Matplotlib / Seaborn": ["C13"],
        "Power BI": ["C13", "C16"],
        "Tableau": ["C13", "C16"],
    },
    "Q_C5": {  # B5 — MLOps
        "MLflow": ["C17"],
        "DVC": ["C17"],
        "Docker / Kubernetes": ["C18", "C19"],
        "GitHub Actions (CI ML)": ["C19"],
    },
}


def canonical_competence_id(comp_id: str) -> str:
    for canonical, group in SIMILAR_COMPETENCE_GROUPS.items():
        if comp_id in group:
            return canonical
    return comp_id


# -------------------------------------------------------
# Prétraitement texte
# -------------------------------------------------------
def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9àâäãçéèêëîïôöùûüñ'\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# -------------------------------------------------------
# Modèles locaux (cached)
# -------------------------------------------------------
@lru_cache(maxsize=1)
def _load_sentence_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> SentenceTransformer:
    logger.info("Chargement du modèle d'embedding %s", model_name)
    return SentenceTransformer(model_name, device="cpu")


@lru_cache(maxsize=1)
def _load_generation_model(model_name: str = DEFAULT_GEN_MODEL):
    logger.info("Chargement du modèle génératif %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model


def embed_texts(texts: List[str], model_name: str = DEFAULT_EMBEDDING_MODEL) -> np.ndarray:
    if len(texts) == 0:
        return np.zeros((0, 384), dtype=np.float32)
    model = _load_sentence_model(model_name)
    embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
    return embeddings.astype(np.float32)


# -------------------------------------------------------
# Embeddings des compétences (cache disque)
# -------------------------------------------------------
def _cache_signature(referentiel: Referentiel, model_name: str) -> str:
    ref_sig = f"{referentiel.version}_{referentiel.source_path.stat().st_mtime if referentiel.source_path else ''}"
    raw = f"{ref_sig}_{model_name}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def build_competence_embeddings(
    referentiel: Referentiel,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> Dict[str, np.ndarray]:
    signature = _cache_signature(referentiel, model_name)
    cache_file = CACHE_DIR / f"competence_embeddings_{signature}.joblib"

    if cache_file.exists():
        try:
            logger.info("Chargement des embeddings compétences depuis le cache")
            cached = load(cache_file)
            # Validation dimensionnelle : si le cache provient d'un mock (tests) ou d'un modèle différent, on régénère.
            sample_emb = embed_texts(["sample"], model_name)
            expected_dim = sample_emb.shape[1] if sample_emb.size > 0 else None
            dims_ok = expected_dim is None or all(v.shape[0] == expected_dim for v in cached.values())
            if dims_ok:
                return cached
            logger.warning(
                "Cache d'embeddings invalide (dim attendue %s, trouvé %s), reconstruction en cours…",
                expected_dim,
                {k: v.shape[0] for k, v in list(cached.items())[:3]},
            )
        except Exception:
            logger.warning("Cache d'embeddings corrompu, reconstruction en cours…")

    comp_texts = []
    comp_ids = []
    for bloc in referentiel.blocs:
        for comp in bloc.competences:
            comp_ids.append(comp.id)
            comp_texts.append(f"{comp.nom}. {comp.description}")

    embeddings = embed_texts([normalize_text(t) for t in comp_texts], model_name)
    comp_embeddings = {cid: embeddings[i] for i, cid in enumerate(comp_ids)}

    dump(comp_embeddings, cache_file)
    return comp_embeddings


# -------------------------------------------------------
# Scoring
# -------------------------------------------------------
LIKERT_SCORE_MAP = {1: 0.08, 2: 0.25, 3: 0.55, 4: 0.78, 5: 0.95}


def score_likert(responses: UserResponses, referentiel: Referentiel) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for q in referentiel.questions.likert:
        response = responses.likert.get(q.id)
        if response is None:
            continue
        comp_list = LIKERT_COMP_MAPPING.get(q.id, q.competencesLiees)
        score = LIKERT_SCORE_MAP.get(response, response / 5)
        for comp_id in comp_list:
            scores[comp_id] = max(scores.get(comp_id, 0), score)
    return scores


def score_multiple_choice(responses: UserResponses, referentiel: Referentiel) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for q in referentiel.questions.choixMultiples:
        selected = responses.choixMultiples.get(q.id, [])
        if not selected:
            continue
        option_map = MULTI_OPTION_MAPPING.get(q.id, {})
        for opt in selected:
            comp_list = option_map.get(opt, [])
            if not comp_list:
                # fallback: répartir sur compétences liées génériques si aucune correspondance spécifique
                comp_list = q.competencesLiees
            for comp_id in comp_list:
                # Chaque sélection alimente directement la compétence associée (max pour éviter doublons)
                scores[comp_id] = max(scores.get(comp_id, 0), 0.75)
    return scores


def score_open_questions(
    responses: UserResponses,
    competence_embeddings: Dict[str, np.ndarray],
    referentiel: Referentiel,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> Tuple[Dict[str, float], List[CompetenceEvidence], CalibrationStats]:
    """
    Score des questions ouvertes avec calibration avancée.
    
    Retourne : (scores, evidences, calibration_stats)
    """
    # Filtrer et normaliser les textes
    texts_raw = [t for t in responses.ouvertes.values() if t and t.strip()]
    texts = [normalize_text(t) for t in texts_raw]
    
    # Filtrer les textes trop courts
    valid_texts = []
    valid_texts_raw = []
    for i, t in enumerate(texts):
        if len(t.split()) >= MIN_TEXT_LENGTH:
            valid_texts.append(t)
            valid_texts_raw.append(texts_raw[i])
    
    if not valid_texts:
        empty_stats = CalibrationStats(method="none", n_samples=0)
        return {comp_id: 0.0 for comp_id in competence_embeddings.keys()}, [], empty_stats
    
    # Générer embeddings
    resp_embeddings = embed_texts(valid_texts, model_name)
    
    # Extraire noms de compétences
    comp_names = {c.id: c.nom for bloc in referentiel.blocs for c in bloc.competences}
    
    # Appeler le moteur de scoring avancé
    scores, evidences, stats = score_open_questions_calibrated(
        valid_texts_raw,
        competence_embeddings,
        resp_embeddings,
        comp_names,
    )
    
    return scores, evidences, stats


def aggregate_competence_scores(
    likert_scores: Dict[str, float],
    open_scores: Dict[str, float],
    multi_scores: Dict[str, float],
    participation: float = 0.0,  # Conservé pour compatibilité mais inutilisé
) -> Dict[str, float]:
    """
    Agrégation avancée utilisant la stratégie configurée.
    """
    raw = aggregate_competence_scores_advanced(likert_scores, open_scores, multi_scores)
    return merge_competence_clusters(raw)


def merge_competence_clusters(competence_scores: Dict[str, float]) -> Dict[str, float]:
    """Fusionne les compétences proches (ex: C12/C14/C15) pour éviter la duplication.

    Logique : on prend le max dans le groupe pour ne pas pénaliser un profil qui
    mentionne une seule variante, puis on répercute ce score fusionné sur tous les
    identifiants du groupe afin de garder la compatibilité avec le référentiel
    (metiers, blocs, affichage).
    """

    fused: Dict[str, float] = competence_scores.copy()

    for canonical, group in SIMILAR_COMPETENCE_GROUPS.items():
        scores = [competence_scores.get(cid, 0) for cid in group]
        if not scores:
            continue
        fused_score = max(scores)
        for cid in group:
            fused[cid] = fused_score
        fused[canonical] = fused_score

    return fused


def compute_bloc_scores(
    competence_scores: Dict[str, float],
    referentiel: Referentiel,
) -> List[BlocScore]:
    """
    Calcul des scores par bloc avec stratégie top-k avancée.
    """
    # Préparer les mappings pour le moteur avancé
    bloc_competences = {b.id: [c.id for c in b.competences] for b in referentiel.blocs}
    bloc_names = {b.id: b.nom for b in referentiel.blocs}
    
    # Appeler le moteur avancé
    bloc_scores_dicts = compute_bloc_scores_advanced(competence_scores, bloc_competences, bloc_names)
    
    # Convertir en BlocScore objects
    bloc_scores = []
    for bs_dict in bloc_scores_dicts:
        bloc_scores.append(
            BlocScore(
                blocId=bs_dict["blocId"],
                blocNom=bs_dict["blocNom"],
                score=bs_dict["score"],
                competenceScores=bs_dict["competenceScores"],
            )
        )
    
    return bloc_scores


def recommend_jobs(
    bloc_scores: List[BlocScore],
    competence_scores: Dict[str, float],
    referentiel: Referentiel,
) -> List[Recommendation]:
    bloc_map = {b.blocId: b.score for b in bloc_scores}
    avg_skill = np.mean(list(competence_scores.values())) if competence_scores else 0.0
    # Bloc dominant : on veut favoriser les métiers alignés sur le bloc le mieux scoré
    dominant_bloc = max(bloc_scores, key=lambda b: b.score).blocId if bloc_scores else None

    recommendations: List[Recommendation] = []
    for metier in referentiel.metiers:
        required_scores = [competence_scores.get(cid, 0) for cid in metier.competencesRequises]
        score_couv = float(np.mean(required_scores)) if required_scores else 0.0

        bloc_score = np.mean([bloc_map.get(bid, 0) for bid in metier.blocsClés]) if metier.blocsClés else 0.0
        final = 0.60 * bloc_score + 0.40 * score_couv

        # Pénalité senior si couverture < seuil
        if score_couv < metier.seuilMinimum:
            ratio = max(0.35, score_couv / max(metier.seuilMinimum, 1e-6))
            final *= ratio

        # Bonus si le bloc dominant de l'utilisateur est clé pour ce métier, sinon légère pénalité
        if dominant_bloc and metier.blocsClés:
            if dominant_bloc in metier.blocsClés:
                final *= 1.08
            else:
                final *= 0.9

        final = float(np.clip(final, 0, 1))

        if final >= 0.6:
            compat = "excellente"
        elif final >= 0.45:
            compat = "bonne"
        elif final >= 0.30:
            compat = "moyenne"
        else:
            compat = "faible"

        missing = [cid for cid in metier.competencesRequises if competence_scores.get(cid, 0) < 0.35]
        recommendations.append(
            Recommendation(
                metier=metier,
                score=final,
                scoreCouverture=score_couv,
                competencesManquantes=missing,
                compatibilite=compat,
            )
        )

    recommendations.sort(key=lambda r: r.score, reverse=True)
    return recommendations[:3]


# -------------------------------------------------------
# RAG enrichi sur référentiel
# -------------------------------------------------------
def retrieve_context(
    query_texts: List[str],
    referentiel: Referentiel,
    competence_embeddings: Dict[str, np.ndarray],
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    if not query_texts:
        return []
    q_emb = embed_texts([normalize_text(" ".join(query_texts))])
    if q_emb.shape[0] == 0:
        return []
    q_emb = q_emb[0].reshape(1, -1)

    scored: List[Tuple[str, float]] = []
    for bloc in referentiel.blocs:
        for comp in bloc.competences:
            emb = competence_embeddings.get(comp.id)
            if emb is None:
                continue
            sim = float(cosine_similarity(q_emb, emb.reshape(1, -1))[0][0])
            scored.append((f"{comp.nom} ({bloc.nom}) - {comp.description}", sim))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def build_rich_rag_context(
    result: "AnalysisResult",
    responses: UserResponses,
    referentiel: Referentiel,
    competence_embeddings: Dict[str, np.ndarray],
) -> str:
    """Construit un contexte RAG enrichi pour les prompts Gemini."""
    comp_names = {c.id: c.nom for b in referentiel.blocs for c in b.competences}
    bloc_names = {b.id: b.nom for b in referentiel.blocs}

    # 1. Compétences fortes/faibles
    fortes_txt = ", ".join(result.competencesFortes[:5]) if result.competencesFortes else "non détectées"
    faibles_txt = ", ".join(result.competencesFaibles[:5]) if result.competencesFaibles else "aucune majeure"

    # 2. Scores blocs (du meilleur au moins bon)
    blocs_sorted = sorted(result.blocsScores, key=lambda b: b.score, reverse=True)
    blocs_txt = " | ".join(
        f"{bloc_names.get(b.blocId, b.blocNom)}: {b.score*100:.0f}%"
        for b in blocs_sorted
    )

    # 3. Métier cible + gap analysis
    target_metier = result.recommandations[0].metier if result.recommandations else None
    target_txt = ""
    if target_metier:
        missing = [comp_names.get(c, c) for c in result.recommandations[0].competencesManquantes[:3]]
        target_txt = (
            f"Métier cible : {target_metier.titre} ({target_metier.niveau}). "
            f"Description : {target_metier.description}. "
            f"Compétences requises manquantes : {', '.join(missing) if missing else 'aucune critique'}."
        )

    # 4. Top-k compétences sémantiquement proches des réponses
    open_texts = [v for v in responses.ouvertes.values() if v and len(v.strip()) > 10]
    rag_chunks = ""
    if open_texts:
        context_chunks = retrieve_context(open_texts, referentiel, competence_embeddings, top_k=4)
        if context_chunks:
            rag_chunks = "Compétences les plus proches des expériences décrites : " + " | ".join(
                f"{text.split(' - ')[0]} ({sim*100:.0f}%)"
                for text, sim in context_chunks
            )

    parts = [
        f"Scores par domaine : {blocs_txt}",
        f"Points forts : {fortes_txt}",
        f"Axes d'amélioration : {faibles_txt}",
    ]
    if target_txt:
        parts.append(target_txt)
    if rag_chunks:
        parts.append(rag_chunks)

    return "\n".join(parts)


# -------------------------------------------------------
# Génération locale (Flan-T5)
# -------------------------------------------------------
def generate_local_text(prompt: str, max_new_tokens: int = 300) -> str:
    """
    Génération locale avec Flan-T5.
    
    CORRECTIFS :
    - Retourne UNIQUEMENT la completion (pas le prompt)
    - Paramètres stabilisés (do_sample=False, num_beams réduit)
    - Post-traitement pour filtrer le bruit
    """
    try:
        tokenizer, model = _load_generation_model(DEFAULT_GEN_MODEL)
        
        # Tronquer le prompt pour éviter débordement
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        
        # Génération avec paramètres stabilisés
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=3,              # Réduit pour stabilité
            do_sample=False,          # Déterministe
            no_repeat_ngram_size=3,
            early_stopping=True,
        )
        
        # CRUCIAL : decoder skip_special_tokens ET enlever le prompt
        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Le modèle T5 retourne parfois le prompt, on le nettoie
        # Heuristique : couper après le dernier ":" ou "Structure attendue"
        completion = full_text
        for marker in ["Structure attendue", "Contraintes :", "Ton concis"]:
            if marker in completion:
                parts = completion.split(marker)
                if len(parts) > 1:
                    completion = parts[-1].strip()
        
        # Post-traitement : si le résultat contient des fragments du prompt, considérer échec
        noise_markers = ["Contexte RAG", "Tu es un coach", "Génère un plan"]
        if any(marker in completion for marker in noise_markers):
            logger.warning("Génération contient des fragments du prompt, fallback template")
            return _fallback_template(prompt, max_new_tokens)
        
        # Si trop court ou vide, fallback
        if len(completion.strip()) < 50:
            logger.warning("Génération trop courte, fallback template")
            return _fallback_template(prompt, max_new_tokens)
        
        return completion.strip()
        
    except Exception as exc:  # pragma: no cover - fallback
        logger.warning("Génération locale indisponible (%s), fallback statique.", exc)
        return _fallback_template(prompt, max_new_tokens)


def _fallback_template(prompt: str, max_new_tokens: int) -> str:
    """Template déterministe en cas d'échec de génération."""
    if "plan" in prompt.lower() or max_new_tokens > 200:
        return (
            "**Phase 1 (0-2 mois) : Fondations**\n"
            "- Réviser Python/SQL : 3h/semaine, exercices pratiques\n"
            "- Suivre 1 cours en ligne aligné métier cible\n"
            "- Documenter apprentissages (blog/GitHub)\n\n"
            "**Phase 2 (2-4 mois) : Projet pratique**\n"
            "- Lancer 1 projet end-to-end (dataset réel)\n"
            "- Appliquer les compétences clés identifiées\n"
            "- Revue hebdomadaire avec mentor/pair\n\n"
            "**Phase 3 (4-6 mois) : Industrialisation**\n"
            "- Déployer le projet (Docker/Cloud)\n"
            "- Tests automatisés + CI/CD\n"
            "- Portfolio public + présentation\n\n"
            "**Ressources** : Coursera/Udemy (certif), GitHub, Kaggle, docs officielles."
        )
    else:
        return (
            "Professionnel Data/IA passionné par l'apprentissage automatique et l'analyse de données. "
            "Expert en Python, SQL et outils de visualisation. "
            "Capacité démontrée à traduire des besoins métier en solutions techniques impactantes."
        )


# -------------------------------------------------------
# Orchestration complète
# -------------------------------------------------------
def analyze_user_profile(
    responses: UserResponses,
    referentiel: Referentiel | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> Tuple[AnalysisResult, ScoringDebugInfo]:
    """
    Analyse complète du profil avec infos de debug.
    
    Retourne : (AnalysisResult, ScoringDebugInfo)
    """
    referentiel = referentiel or load_referentiel()
    competence_embeddings = build_competence_embeddings(referentiel, model_name)

    comp_labels = {c.id: c.nom for bloc in referentiel.blocs for c in bloc.competences}

    likert_scores = score_likert(responses, referentiel)
    multi_scores = score_multiple_choice(responses, referentiel)
    open_scores_dict, evidences, calib_stats = score_open_questions(
        responses, competence_embeddings, referentiel, model_name
    )

    competence_scores = aggregate_competence_scores(
        likert_scores, open_scores_dict, multi_scores, participation=0.0
    )
    bloc_scores = compute_bloc_scores(competence_scores, referentiel)
    recommandations = recommend_jobs(bloc_scores, competence_scores, referentiel)

    comp_sorted = sorted(competence_scores.items(), key=lambda x: x[1], reverse=True)
    fortes = [comp_labels.get(c, c) for c, s in comp_sorted if s >= 0.55][:5]
    faibles = [comp_labels.get(c, c) for c, s in comp_sorted if s < 0.35][:5]
    score_global = float(np.mean(list(competence_scores.values()))) if competence_scores else 0.0

    result = AnalysisResult(
        blocsScores=bloc_scores,
        recommandations=recommandations,
        competencesFortes=fortes,
        competencesFaibles=faibles,
        scoreGlobal=score_global,
    )
    
    # Construire les infos de debug
    debug_info = ScoringDebugInfo(
        calibration_stats=calib_stats,
        top_evidences=evidences,
        raw_scores_distribution={k: open_scores_dict.get(k, 0.0) for k in list(competence_scores.keys())[:10]},
        calibrated_scores_distribution={k: v for k, v in list(competence_scores.items())[:10]},
    )
    
    return result, debug_info


def build_commentary_prompt(result: "AnalysisResult", rag_context: str) -> str:
    """Prompt haute qualité pour l'interprétation du profil."""
    blocs_sorted = sorted(result.blocsScores, key=lambda b: b.score, reverse=True)
    blocs_txt = "\n".join(f"  {b.blocNom} : {b.score*100:.0f}%" for b in blocs_sorted)
    top3 = "\n".join(
        f"  {i+1}. {r.metier.titre} ({r.score*100:.0f}% — {r.compatibilite})"
        for i, r in enumerate(result.recommandations)
    )
    return (
        "Tu es un expert senior en orientation professionnelle Data & IA avec 15 ans d'expérience en recrutement tech.\n\n"
        "Analyse ce profil AISCA et rédige une interprétation professionnelle, nuancée et personnalisée en français.\n\n"
        f"Score global : {result.scoreGlobal*100:.0f}%\n"
        f"Scores par domaine :\n{blocs_txt}\n\n"
        f"Métiers recommandés :\n{top3}\n\n"
        f"Contexte détaillé :\n{rag_context}\n\n"
        "Rédige 2 phrases maximum en texte continu (sans listes, sans markdown) qui :\n"
        "1. Caractérisent le profil et expliquent pourquoi le métier recommandé correspond\n"
        "2. Identifient la lacune principale et donnent une recommandation concrète\n"
        "Ton : expert, direct, personnalisé. Maximum 2 phrases courtes."
    )


def build_progression_prompt(result: "AnalysisResult", rag_context: str, responses: "UserResponses | None" = None) -> str:
    """Prompt haute qualité pour le plan de progression."""
    top_metier = result.recommandations[0].metier if result.recommandations else None
    titre = top_metier.titre if top_metier else "Professionnel Data & IA"
    desc = top_metier.description if top_metier else ""
    fortes = ", ".join(result.competencesFortes[:4]) or "à identifier"
    faibles = ", ".join(result.competencesFaibles[:4]) or "aucune critique"

    # Scores par domaine
    blocs_sorted = sorted(result.blocsScores, key=lambda b: b.score, reverse=True)
    blocs_txt = ", ".join(f"{b.blocNom} {b.score*100:.0f}%" for b in blocs_sorted)

    # Outils maîtrisés et expériences réelles (si responses disponibles)
    tools_str = ""
    xp_section = ""
    if responses is not None:
        tools_used: list[str] = []
        for opts in responses.choixMultiples.values():
            tools_used.extend(opts)
        tools_str = ", ".join(tools_used) if tools_used else "Python, SQL"

        xp_texts = [v.strip() for v in responses.ouvertes.values() if v and len(v.strip()) > 20][:4]
        if xp_texts:
            xp_joined = "\n---\n".join(xp_texts)[:700]
            xp_section = "\nExpériences réelles décrites par la personne (extraits) :\n" + xp_joined

    return (
        "Tu es coach carrière spécialisé en Data & IA.\n"
        "IMPORTANT : génère DIRECTEMENT le plan ci-dessous, sans introduction, sans salutation, sans commentaire.\n\n"
        f"Profil à accompagner :\n"
        f"- Métier cible : {titre} ({desc})\n"
        f"- Score global : {result.scoreGlobal*100:.0f}%\n"
        f"- Scores par domaine : {blocs_txt}\n"
        f"- Outils déjà maîtrisés : {tools_str}\n"
        f"- Points forts (NE PAS retravailler) : {fortes}\n"
        f"- Lacunes prioritaires (FOCUS DU PLAN) : {faibles}\n"
        f"{xp_section}\n"
        f"Contexte sémantique :\n{rag_context}\n\n"
        "Génère un plan de progression PERSONNALISÉ en 3 phases sur 6 mois.\n"
        "IMPORTANT : ne pas recommander des outils déjà maîtrisés, cibler uniquement les lacunes.\n\n"
        "## Phase 1 — Fondations (mois 1-2)\n"
        "- 2 actions ciblées sur les lacunes, chacune avec une ressource précise (cours ou outil)\n"
        "- 1 livrable mesurable\n\n"
        "## Phase 2 — Projet pratique (mois 3-4)\n"
        "- 1 mini-projet ancré dans le secteur réel (thème + stack précis)\n"
        "- 1 livrable (GitHub ou démo)\n\n"
        "## Phase 3 — Industrialisation (mois 5-6)\n"
        "- 1 certification ou déploiement ciblé sur le métier cible\n"
        "- 1 action de visibilité (article, open source ou conférence)\n\n"
        "Règles : listes courtes, ressources nominatives, pas de généralités."
    )


def build_bio_prompt(result: "AnalysisResult", responses: UserResponses) -> str:
    """Prompt haute qualité pour la bio LinkedIn."""
    target = result.recommandations[0].metier.titre if result.recommandations else "Data & IA"
    tools_used = []
    for opts in responses.choixMultiples.values():
        tools_used.extend(opts)
    tools_str = ", ".join(tools_used) if tools_used else "Python, SQL"
    fortes = ", ".join(result.competencesFortes[:5]) if result.competencesFortes else "data science"
    faibles = ", ".join(result.competencesFaibles[:3]) if result.competencesFaibles else ""

    # Scores par domaine (du plus fort au plus faible)
    blocs_sorted = sorted(result.blocsScores, key=lambda b: b.score, reverse=True)
    blocs_txt = ", ".join(f"{b.blocNom} {b.score*100:.0f}%" for b in blocs_sorted)

    # Prendre les 3 meilleures réponses ouvertes non vides (max 700 chars)
    xp_texts = [v.strip() for v in responses.ouvertes.values() if v and len(v.strip()) > 20][:3]
    xp_str = " | ".join(xp_texts)[:700] if xp_texts else ""

    return (
        "Tu es expert en personal branding pour profils Data & IA.\n"
        "IMPORTANT : écris DIRECTEMENT les 3 phrases, sans titre, sans introduction, sans commentaire.\n\n"
        f"Profil :\n"
        f"- Métier cible : {target}\n"
        f"- Scores par domaine : {blocs_txt}\n"
        f"- Compétences fortes : {fortes}\n"
        f"- Axes d'amélioration : {faibles}\n"
        f"- Outils maîtrisés : {tools_str}\n"
        f"- Extraits d'expériences réelles : {xp_str}\n\n"
        "Rédige exactement 3 phrases en français :\n"
        "1. Accroche sur la valeur apportée dans le secteur réel de la personne "
        "(tirée des expériences ci-dessus, ne commence PAS par 'Je suis')\n"
        "2. Expertise technique avec 2-3 outils cités dans le profil ci-dessus\n"
        "3. Impact business mesurable ou ambition cohérente avec le métier cible\n\n"
        "Règles absolues : utilise les données réelles du profil (secteur, outils, métriques), "
        "pas de généralités, pas de buzzwords."
    )


def enrich_with_generation(
    result: "AnalysisResult",
    responses: UserResponses,
    referentiel: Referentiel,
    competence_embeddings: Dict[str, np.ndarray],
) -> "AnalysisResult":
    from .genai_client import call_gemini, enrich_short_input  # noqa: PLC0415

    # EF4.1 — enrichissement conditionnel des saisies trop courtes
    for qid, text in list(responses.ouvertes.items()):
        if text and len(text.strip().split()) < 5:
            enriched = enrich_short_input(text)
            if enriched:
                responses.ouvertes[qid] = enriched
                logger.info("Saisie enrichie via Gemini pour %s", qid)

    rag_context = build_rich_rag_context(result, responses, referentiel, competence_embeddings)

    # Appel 1 — Interprétation globale (nouveau)
    commentary_prompt = build_commentary_prompt(result, rag_context)
    commentary = call_gemini(commentary_prompt, max_tokens=200)
    if commentary:
        result.analysisCommentary = commentary

    # Appel 2 (EF4.2) — Plan de progression
    plan_prompt = build_progression_prompt(result, rag_context, responses)
    result.planProgression = call_gemini(plan_prompt, max_tokens=700)

    # Appel 3 (EF4.3) — Bio professionnelle
    bio_prompt = build_bio_prompt(result, responses)
    result.bioProfessionnelle = call_gemini(bio_prompt, max_tokens=400)
    return result


def full_pipeline(
    responses: UserResponses,
    referentiel: Referentiel | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> Tuple[AnalysisResult, ScoringDebugInfo]:
    """
    Pipeline complet : analyse + génération + debug info.
    
    Retourne : (AnalysisResult, ScoringDebugInfo)
    """
    referentiel = referentiel or load_referentiel()
    competence_embeddings = build_competence_embeddings(referentiel, model_name)
    analysis, debug_info = analyze_user_profile(responses, referentiel, model_name)
    analysis = enrich_with_generation(analysis, responses, referentiel, competence_embeddings)
    return analysis, debug_info


__all__ = [
    "normalize_text",
    "embed_texts",
    "build_competence_embeddings",
    "analyze_user_profile",
    "full_pipeline",
    "retrieve_context",
    "build_rich_rag_context",
    "build_commentary_prompt",
    "build_progression_prompt",
    "build_bio_prompt",
]

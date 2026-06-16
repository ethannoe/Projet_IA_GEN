# AISCA — Agent Intelligent Sémantique pour la Cartographie des Compétences

Application Streamlit d'évaluation et d'orientation professionnelle dans le domaine **Data & IA**, développée dans le cadre du **RNCP40875 — Bloc 2** (Expert en Systèmes d'Information).

---

## Fonctionnalités

- **Questionnaire adaptatif** — 10 questions (5 Likert + 2 ouvertes + 3 QCM), sans minimum de mots, avec option "pas d'expérience"
- **Scoring sémantique SBERT** — embeddings `paraphrase-multilingual-MiniLM-L12-v2`, similarité cosinus calibrée (percentile)
- **5 domaines évalués** : Data Science & ML · NLP & IA Générative · Data Engineering · Analyse & Visualisation · MLOps
- **Recommandations Top 3 métiers** : Data Scientist, NLP Engineer, Data Engineer, ML Engineer, AI Engineer
- **Gemini 2.5 Flash** (API externe) :
  - Interprétation globale du profil
  - Plan de progression personnalisé
  - Bio professionnelle LinkedIn
  - Enrichissement des saisies courtes
- **Fallback local** Flan-T5 si Gemini non configuré
- **Caching JSON** des réponses Gemini (évite les appels redondants)
- **Export PDF** du rapport complet (scores, métiers, plan, bio)
- **Persistance JSON** des sessions dans `sessions/`

---

## Architecture

```
aisca-career-navigator/
├── app.py                     # Page d'accueil Streamlit
├── pages/
│   ├── 1_Introduction.py
│   ├── 2_Auto_evaluation.py   # Questions Likert
│   ├── 3_Experiences.py       # Questions ouvertes (SBERT)
│   ├── 4_Competences.py       # QCM outils/frameworks
│   ├── 5_Analyse.py           # Lancement du pipeline
│   ├── 6_Resultats.py         # Résultats + export PDF
│   └── 7_Debug_Scoring.py     # Transparence du scoring
├── backend/
│   ├── pipeline.py            # Pipeline NLP/RAG complet
│   ├── genai_client.py        # Client Gemini 2.5 Flash + caching
│   ├── data_models.py         # Dataclasses (Referentiel, AnalysisResult…)
│   ├── scoring_engine.py      # Calibration percentile, agrégation
│   ├── scoring_config.py      # Paramètres du scoring
│   └── api.py                 # Endpoints REST (FastAPI)
├── ui/
│   ├── components.py          # Composants Streamlit réutilisables
│   └── styles.css             # Thème bleu (Blue 900/600/50)
├── src/data/
│   └── referentiel.json       # 5 blocs · 20 compétences · 5 métiers · 10 questions
├── tests/
│   ├── test_pipeline.py
│   └── test_scoring_advanced.py
├── sessions/                  # Sessions sauvegardées (JSON, gitignorées)
├── requirements.txt
└── download_models.py         # Pré-téléchargement des modèles HF
```

---

## Technologies

| Rôle | Technologie |
|---|---|
| Interface | Streamlit 1.40+ |
| Embeddings | `sentence-transformers` (SBERT MiniLM-L12-v2) |
| Similarité | `scikit-learn` — `cosine_similarity` |
| IA Générative (principale) | Gemini 2.5 Flash via `google-genai` SDK |
| IA Générative (fallback) | Flan-T5 Small (local, CPU) |
| Export PDF | `fpdf2` 2.7+ |
| Visualisations | Plotly |
| Caching embeddings | `joblib` |
| Données | JSON (référentiel) + JSON (sessions) |

---

## Installation

```bash
git clone <repo-url>
cd aisca-career-navigator

python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Pré-télécharger les modèles Hugging Face (recommandé)
python download_models.py
```

---

## Lancement

```bash
streamlit run app.py
```

L'application est disponible sur `http://localhost:8501`.

---

## Configuration Gemini (recommandé)

Sans clé Gemini, le plan et la bio sont générés par Flan-T5 local (qualité limitée). L'interprétation du profil n'est pas disponible.

**Pour activer Gemini 2.5 Flash :**

```bash
export GEMINI_API_KEY="votre_cle_api"
streamlit run app.py
```

Obtenez une clé gratuite sur [Google AI Studio](https://aistudio.google.com/app/apikey).

Le cache des réponses Gemini est stocké dans `~/.cache/aisca/genai_cache.json`. Les appels identiques ne recontactent pas l'API.

---

## Fonctionnement du scoring

### Pipeline complet

1. **Questions Likert** → scores directs par compétence (`LIKERT_SCORE_MAP`)
2. **Questions ouvertes** → embeddings SBERT → similarité cosinus vs compétences → calibration percentile (P50 → 0%, P90 → 100%)
3. **QCM** → chaque outil sélectionné alimente 1-2 compétences associées
4. **Agrégation** → stratégie configurable (moyenne pondérée par défaut)
5. **Scores blocs** → agrégation top-k des compétences du bloc
6. **Recommandations** → score composite (60% blocs-clés + 40% couverture compétences)

### RAG enrichi

Le contexte RAG inclut :
- Scores par domaine (du plus fort au moins fort)
- Compétences fortes et axes d'amélioration
- Analyse des gaps vs métier cible
- Top-4 compétences sémantiquement proches des expériences décrites

Ce contexte alimente les 3 appels Gemini : interprétation, plan, bio.

---

## Questionnaire (v2.1)

**Réduction** : 20 questions → **10 questions** (−50%)

| # | Type | Question | Domaine |
|---|---|---|---|
| L1 | Likert | Python scientifique (NumPy, Pandas, scikit-learn) | B1 |
| L2 | Likert | Deep Learning (réseaux de neurones, PyTorch/TF) | B1 |
| L3 | Likert | Embeddings & représentation sémantique | B2 |
| L4 | Likert | SQL et modélisation de bases de données | B3 |
| L5 | Likert | Déploiement de modèles ML (FastAPI, Docker) | B5 |
| O1 | Ouverte | Projet ML / analyse de données (outils, résultats) | B1, B4 |
| O2 | Ouverte | Expérience NLP / LLM / IA Générative | B2 |
| C1 | QCM | Frameworks ML/DL utilisés | B1 |
| C2 | QCM | Outils NLP / LLM utilisés | B2 |
| C3 | QCM | Outils MLOps / déploiement | B5 |

**Questions retirées (justification) :**
- Q_L2 (Algorithmes ML) → couvert par Q_C1 (scikit-learn, XGBoost)
- Q_L4 (NLP texte) → couvert par Q_L3 (embeddings) + Q_C2
- Q_L6 (LLM) → couvert par Q_C2 (OpenAI API, Ollama)
- Q_L8 (ETL/orchestration) → B3 couvert par Q_L4 SQL + sémantique ouverte
- Q_L10 (MLOps suivi) → redondant avec Q_C3 (MLflow, DVC)
- Q_O3 (pipeline Data) → bloquant pour les profils sans expérience DE
- Q_O4 (déploiement prod) → bloquant pour les profils junior/étudiant
- Q_O5 (analyse complexe) → redondant avec Q_O1
- Q_C3 (outils DE) → B3 couvert par SQL Likert + sémantique ouverte
- Q_C4 (outils viz) → B4 couvert par analyse sémantique des questions ouvertes

---

## Export PDF

Le rapport PDF inclut (dans l'ordre) :
1. En-tête avec score global
2. Interprétation du profil (Gemini, si disponible)
3. Scores par domaine (tableau trié)
4. Top 3 métiers recommandés avec gap analysis
5. Compétences fortes et axes de progression
6. Plan de progression (3 phases, 6 mois)
7. Bio professionnelle LinkedIn

Encodage : Latin-1 (accents français préservés). Généré par `fpdf2`.

---

## Variables d'environnement

| Variable | Défaut | Description |
|---|---|---|
| `GEMINI_API_KEY` | _(vide)_ | Clé API Google Gemini (optionnelle) |

---

## Tests

```bash
pytest tests/ -v
```

Les tests vérifient :
- Calibration statistique (monotonie, bornes)
- Discrimination entre profils (ML ≠ NLP ≠ DE)
- Scoring minimum pour profils vides
- Peuplement des evidences et stats de calibration

---

## Bonnes pratiques de sécurité

- Ne jamais committer `GEMINI_API_KEY` dans le code ou les fichiers de configuration
- Le cache Gemini (`~/.cache/aisca/`) est hors du dépôt
- Les sessions (`sessions/`) sont dans `.gitignore`

---

## Contexte académique

Projet développé dans le cadre du **RNCP40875 — Bloc 2 : Conception et développement d'applications IA**.

Critères validés :
- Pipeline NLP local (SBERT + cosinus + calibration)
- API GenAI externe (Gemini 2.5 Flash) avec caching
- RAG enrichi sur référentiel de compétences
- Export de données structurées (PDF, JSON sessions)
- Interface Streamlit multipage

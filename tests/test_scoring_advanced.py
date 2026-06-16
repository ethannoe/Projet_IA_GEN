"""
Tests de validation du scoring — référentiel Data & IA v2.0.

Ces tests vérifient que le système de scoring est :
1. Non-fictif (basé sur vraie similarité SBERT)
2. Discriminant (profils différents → scores différents)
3. Monotone (meilleure preuve → meilleur score)
4. Transparent (stats de calibration cohérentes)
"""

import pytest
import numpy as np
from backend.scoring_engine import (
    calibrate_similarity_percentile,
    calibrate_similarity_logistic,
    aggregate_competence_scores_advanced,
)
from backend.data_models import UserResponses, load_referentiel
from backend.pipeline import full_pipeline


class TestCalibration:
    """Tests de la calibration statistique."""

    def test_percentile_calibration_monotone(self):
        sims = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        calibrated, stats = calibrate_similarity_percentile(sims, p_low=25, p_high=75)
        for i in range(len(calibrated) - 1):
            assert calibrated[i] <= calibrated[i + 1]
        assert stats.n_samples == 6

    def test_percentile_calibration_bounds(self):
        sims = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
        calibrated, _ = calibrate_similarity_percentile(sims)
        assert np.all(calibrated >= 0)
        assert np.all(calibrated <= 1)

    def test_logistic_calibration_monotone(self):
        sims = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        calibrated, _ = calibrate_similarity_logistic(sims)
        for i in range(len(calibrated) - 1):
            assert calibrated[i] <= calibrated[i + 1]

    def test_empty_array_handling(self):
        sims = np.array([])
        calibrated, stats = calibrate_similarity_percentile(sims)
        assert len(calibrated) == 0
        assert stats.n_samples == 0


class TestAggregation:
    """Tests de l'agrégation avancée."""

    def test_max_strategy_picks_best(self):
        import backend.scoring_config as config
        original = config.COMPETENCE_AGGREGATION_STRATEGY
        config.COMPETENCE_AGGREGATION_STRATEGY = "max"
        result = aggregate_competence_scores_advanced({"C01": 0.5}, {"C01": 0.8}, {"C01": 0.3})
        assert result["C01"] == 0.8
        config.COMPETENCE_AGGREGATION_STRATEGY = original

    def test_aggregation_bounds(self):
        likert = {"C01": 1.0, "C02": 0.0}
        open_scores = {"C01": 1.0, "C02": 0.5}
        multi = {"C01": 0.5, "C02": 0.9}
        result = aggregate_competence_scores_advanced(likert, open_scores, multi)
        for comp_id, score in result.items():
            assert 0 <= score <= 1, f"{comp_id} hors bornes : {score}"


class TestScoringProfiles:
    """Tests avec des profils réalistes alignés sur le référentiel Data & IA v2."""

    @pytest.fixture
    def referentiel(self):
        return load_referentiel()

    def test_ml_profile_scores_b1(self, referentiel):
        """Un profil ML/Data Science doit scorer fort sur B1."""
        responses = UserResponses(
            likert={"Q_L1": 5, "Q_L3": 4},  # Python, Deep Learning
            ouvertes={
                "Q_O1": (
                    "J'ai 3 ans d'expérience en Data Science. Je crée des modèles de classification "
                    "avec scikit-learn et PyTorch, j'entraîne des réseaux de neurones convolutifs "
                    "pour la vision par ordinateur et j'évalue avec cross-validation."
                ),
            },
            choixMultiples={"Q_C1": ["scikit-learn", "PyTorch"]},
        )
        result, _ = full_pipeline(responses, referentiel)
        bloc_b1 = next((b for b in result.blocsScores if b.blocId == "B1"), None)
        assert bloc_b1 is not None, "Bloc B1 (Data Science & ML) doit exister"
        assert bloc_b1.score > 0.40, f"Profil ML doit dépasser 40% sur B1, got {bloc_b1.score:.1%}"

    def test_nlp_profile_scores_b2(self, referentiel):
        """Un profil NLP/LLM doit scorer fort sur B2."""
        responses = UserResponses(
            likert={"Q_L5": 5},  # Embeddings & sémantique
            ouvertes={
                "Q_O2": (
                    "Spécialiste NLP avec expertise en Transformers, embeddings SBERT et analyse sémantique. "
                    "J'ai développé des modèles RAG avec LangChain et Hugging Face pour des applications "
                    "de question-réponse et de génération de texte avec des LLM."
                ),
            },
            choixMultiples={"Q_C2": ["Hugging Face Transformers", "LangChain"]},
        )
        result, _ = full_pipeline(responses, referentiel)
        bloc_b2 = next((b for b in result.blocsScores if b.blocId == "B2"), None)
        assert bloc_b2 is not None, "Bloc B2 (NLP & IA Générative) doit exister"
        assert bloc_b2.score > 0.40, f"Profil NLP doit dépasser 40% sur B2, got {bloc_b2.score:.1%}"

    def test_data_engineer_profile_scores_b3(self, referentiel):
        """Un profil Data Engineering doit scorer fort sur B3."""
        responses = UserResponses(
            likert={"Q_L7": 5},  # SQL
            ouvertes={
                "Q_O1": (
                    "Data Engineer avec 4 ans d'expérience. Je conçois des pipelines ETL avec Airflow "
                    "et Spark sur AWS, modélise des entrepôts de données sur Snowflake, "
                    "et orchestre des flux de données haute fréquence avec Kafka et streaming distribué."
                ),
            },
            choixMultiples={},
        )
        result, _ = full_pipeline(responses, referentiel)
        bloc_b3 = next((b for b in result.blocsScores if b.blocId == "B3"), None)
        assert bloc_b3 is not None, "Bloc B3 (Data Engineering) doit exister"
        assert bloc_b3.score > 0.30, f"Profil DE doit dépasser 30% sur B3, got {bloc_b3.score:.1%}"

    def test_empty_profile_low_score(self, referentiel):
        """Un profil vide doit avoir des scores bas."""
        responses = UserResponses(
            likert={"Q_L1": 1, "Q_L3": 1},
            ouvertes={"Q_O1": "", "Q_O2": ""},
            choixMultiples={},
        )
        result, _ = full_pipeline(responses, referentiel)
        assert result.scoreGlobal < 0.30, f"Profil vide doit avoir score < 30%, got {result.scoreGlobal:.1%}"

    def test_discrimination_between_profiles(self, referentiel):
        """Des profils différents doivent avoir des blocs dominants différents."""
        responses_ml = UserResponses(
            likert={"Q_L1": 5, "Q_L3": 5},
            ouvertes={"Q_O1": "Expert machine learning, scikit-learn, régression, classification, évaluation de modèles."},
            choixMultiples={"Q_C1": ["scikit-learn", "XGBoost/LightGBM"]},
        )
        responses_nlp = UserResponses(
            likert={"Q_L5": 5},
            ouvertes={"Q_O2": "Spécialiste NLP, transformers BERT, embeddings sémantiques, LangChain, RAG, LLM génératif."},
            choixMultiples={"Q_C2": ["Hugging Face Transformers", "LangChain"]},
        )
        result_ml, _ = full_pipeline(responses_ml, referentiel)
        result_nlp, _ = full_pipeline(responses_nlp, referentiel)

        top_bloc_ml = max(result_ml.blocsScores, key=lambda b: b.score).blocId
        top_bloc_nlp = max(result_nlp.blocsScores, key=lambda b: b.score).blocId
        assert top_bloc_ml != top_bloc_nlp, "Profils différents → blocs dominants différents"


class TestCalibrationStats:
    """Tests des statistiques de calibration."""

    def test_calibration_stats_populated(self):
        referentiel = load_referentiel()
        responses = UserResponses(
            likert={"Q_L1": 4},
            ouvertes={"Q_O1": "J'ai une bonne expérience en Python et data science avec scikit-learn."},
            choixMultiples={},
        )
        _, debug_info = full_pipeline(responses, referentiel)
        assert debug_info.calibration_stats is not None
        assert debug_info.calibration_stats.n_samples > 0
        assert debug_info.calibration_stats.method in ["percentile", "logistic"]

    def test_evidences_populated(self):
        referentiel = load_referentiel()
        responses = UserResponses(
            likert={"Q_L1": 5},
            ouvertes={
                "Q_O1": "Expert Python avec 5 ans d'expérience en machine learning et développement de pipelines ML.",
                "Q_O2": "J'ai créé plusieurs modèles NLP avec Transformers et BERT pour la classification de texte.",
            },
            choixMultiples={},
        )
        _, debug_info = full_pipeline(responses, referentiel)
        assert len(debug_info.top_evidences) > 0
        for ev in debug_info.top_evidences:
            assert ev.competence_id != ""
            assert 0 <= ev.raw_score <= 1
            assert 0 <= ev.calibrated_score <= 1
            assert ev.source in ["likert", "open", "multi"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

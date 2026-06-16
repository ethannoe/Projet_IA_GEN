"""
Module de scoring avancé avec calibration statistique.

Ce module implémente un scoring non-fictif basé sur :
- Calibration percentile/logistic des similarités SBERT brutes
- Agrégation max (meilleure preuve) au lieu de moyenne écrasante
- Transparence : stats de calibration et preuves par compétence
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .scoring_config import (
    CALIBRATION_METHOD,
    PERCENTILE_LOW,
    PERCENTILE_HIGH,
    LOGISTIC_MU,
    LOGISTIC_SIGMA,
    COMPETENCE_AGGREGATION_STRATEGY,
    WEIGHTS,
    MIN_SIMILARITY_THRESHOLD,
    MIN_TEXT_LENGTH,
    BLOC_AGGREGATION_STRATEGY,
    BLOC_TOP_K,
    BLOC_WEIGHT_ALL,
    BLOC_WEIGHT_TOP,
    BLOC_WEIGHTS,
    DEBUG_MODE,
    DEBUG_TOP_EVIDENCES,
)

logger = logging.getLogger(__name__)


@dataclass
class CalibrationStats:
    """Statistiques de calibration pour transparence."""
    p50: float = 0.0
    p90: float = 0.0
    mean: float = 0.0
    std: float = 0.0
    n_samples: int = 0
    method: str = "percentile"


@dataclass
class CompetenceEvidence:
    """Preuve d'une compétence (pour debug/transparence)."""
    competence_id: str
    competence_name: str
    raw_score: float
    calibrated_score: float
    source: str  # "likert", "open", "multi"
    evidence_text: str = ""
    similarity: float = 0.0


@dataclass
class ScoringDebugInfo:
    """Informations de debug pour transparence."""
    calibration_stats: CalibrationStats
    top_evidences: List[CompetenceEvidence] = field(default_factory=list)
    raw_scores_distribution: Dict[str, float] = field(default_factory=dict)
    calibrated_scores_distribution: Dict[str, float] = field(default_factory=dict)


def calibrate_similarity_percentile(
    similarities: np.ndarray,
    p_low: float = PERCENTILE_LOW,
    p_high: float = PERCENTILE_HIGH,
) -> Tuple[np.ndarray, CalibrationStats]:
    """
    Calibration par percentiles : transforme [P_low, P_high] → [0, 1].
    
    Cette méthode est non-fictive car elle se base uniquement sur la distribution
    observée des similarités réelles.
    """
    if len(similarities) == 0:
        return similarities, CalibrationStats()
    
    p_low_val = np.percentile(similarities, p_low)
    p_high_val = np.percentile(similarities, p_high)
    
    # Éviter division par zéro
    if p_high_val - p_low_val < 1e-6:
        calibrated = np.clip(similarities, 0, 1)
    else:
        calibrated = (similarities - p_low_val) / (p_high_val - p_low_val)
        calibrated = np.clip(calibrated, 0, 1)
    
    stats = CalibrationStats(
        p50=float(np.percentile(similarities, 50)),
        p90=float(np.percentile(similarities, 90)),
        mean=float(np.mean(similarities)),
        std=float(np.std(similarities)),
        n_samples=len(similarities),
        method="percentile",
    )
    
    return calibrated, stats


def calibrate_similarity_logistic(
    similarities: np.ndarray,
    mu: Optional[float] = None,
    sigma: Optional[float] = None,
) -> Tuple[np.ndarray, CalibrationStats]:
    """
    Calibration logistique : sigmoid((x - mu) / sigma).
    
    Si mu/sigma non fournis, calculés sur la distribution observée.
    """
    if len(similarities) == 0:
        return similarities, CalibrationStats()
    
    if mu is None:
        mu = float(np.mean(similarities))
    if sigma is None:
        sigma = max(float(np.std(similarities)), 0.05)  # Éviter sigma trop petit
    
    calibrated = 1 / (1 + np.exp(-(similarities - mu) / sigma))
    calibrated = np.clip(calibrated, 0, 1)
    
    stats = CalibrationStats(
        p50=float(np.percentile(similarities, 50)),
        p90=float(np.percentile(similarities, 90)),
        mean=float(np.mean(similarities)),
        std=float(np.std(similarities)),
        n_samples=len(similarities),
        method="logistic",
    )
    
    return calibrated, stats


def score_open_questions_calibrated(
    response_texts: List[str],
    competence_embeddings: Dict[str, np.ndarray],
    response_embeddings: np.ndarray,
    competence_names: Dict[str, str],
) -> Tuple[Dict[str, float], List[CompetenceEvidence], CalibrationStats]:
    """
    Score des réponses ouvertes avec calibration.
    
    Stratégie :
    1. Calculer toutes les similarités (réponses × compétences)
    2. Calibrer la distribution globale
    3. Pour chaque compétence : prendre le MAX des similarités calibrées (meilleure preuve)
    """
    if len(response_texts) == 0 or response_embeddings.shape[0] == 0:
        return {}, [], CalibrationStats()
    
    # Calculer toutes les similarités
    all_similarities = []
    comp_raw_scores: Dict[str, List[Tuple[float, int]]] = {cid: [] for cid in competence_embeddings.keys()}
    
    for comp_id, comp_emb in competence_embeddings.items():
        comp_emb_2d = comp_emb.reshape(1, -1)
        sims = cosine_similarity(response_embeddings, comp_emb_2d).flatten()
        
        for i, sim in enumerate(sims):
            if sim >= MIN_SIMILARITY_THRESHOLD:
                comp_raw_scores[comp_id].append((float(sim), i))
                all_similarities.append(float(sim))
    
    # Calibration globale
    if len(all_similarities) == 0:
        return {cid: 0.0 for cid in competence_embeddings.keys()}, [], CalibrationStats()
    
    all_sims_array = np.array(all_similarities)
    
    if CALIBRATION_METHOD == "logistic":
        calibrated_array, stats = calibrate_similarity_logistic(all_sims_array, LOGISTIC_MU, LOGISTIC_SIGMA)
    else:
        calibrated_array, stats = calibrate_similarity_percentile(all_sims_array, PERCENTILE_LOW, PERCENTILE_HIGH)
    
    # Créer mapping raw → calibrated
    calibration_map = dict(zip(all_similarities, calibrated_array))
    
    # Agréger par compétence (MAX = meilleure preuve)
    scores: Dict[str, float] = {}
    evidences: List[CompetenceEvidence] = []
    
    for comp_id, sim_list in comp_raw_scores.items():
        if not sim_list:
            scores[comp_id] = 0.0
            continue
        
        # Prendre la meilleure preuve (max)
        best_raw, best_idx = max(sim_list, key=lambda x: x[0])
        best_calibrated = calibration_map.get(best_raw, 0.0)
        
        scores[comp_id] = best_calibrated
        
        # Garder trace pour debug
        if DEBUG_MODE and best_calibrated > 0.1:
            evidences.append(
                CompetenceEvidence(
                    competence_id=comp_id,
                    competence_name=competence_names.get(comp_id, comp_id),
                    raw_score=best_raw,
                    calibrated_score=best_calibrated,
                    source="open",
                    evidence_text=response_texts[best_idx][:200] if best_idx < len(response_texts) else "",
                    similarity=best_raw,
                )
            )
    
    # Trier les preuves par score décroissant
    evidences.sort(key=lambda e: e.calibrated_score, reverse=True)
    
    return scores, evidences[:DEBUG_TOP_EVIDENCES * 3], stats


def aggregate_competence_scores_advanced(
    likert_scores: Dict[str, float],
    open_scores: Dict[str, float],
    multi_scores: Dict[str, float],
) -> Dict[str, float]:
    """
    Agrégation avancée : pondération configurable + stratégie max.
    
    Pour chaque compétence, on combine les sources avec les poids configurés.
    Si une source est absente (score = 0), elle ne pénalise pas.
    """
    all_ids = set(likert_scores.keys()) | set(open_scores.keys()) | set(multi_scores.keys())
    aggregated: Dict[str, float] = {}
    
    for comp_id in all_ids:
        # Récupérer les scores de chaque source
        l_score = likert_scores.get(comp_id, 0.0)
        o_score = open_scores.get(comp_id, 0.0)
        m_score = multi_scores.get(comp_id, 0.0)
        
        if COMPETENCE_AGGREGATION_STRATEGY == "max":
            # Prendre le meilleur score (preuve la plus forte)
            aggregated[comp_id] = max(l_score, o_score, m_score)
        
        elif COMPETENCE_AGGREGATION_STRATEGY == "weighted_mean":
            # Moyenne pondérée sur le poids total fixe (évite l'inflation des compétences
            # couvertes par une seule source, ex: SBERT seul → score maximal injustifié)
            total_weight = WEIGHTS["likert"] + WEIGHTS["open"] + WEIGHTS["multi"]
            weighted_sum = (
                WEIGHTS["likert"] * l_score
                + WEIGHTS["open"] * o_score
                + WEIGHTS["multi"] * m_score
            )
            aggregated[comp_id] = weighted_sum / total_weight if total_weight > 0 else 0.0
        
        else:  # mean (ancien comportement)
            aggregated[comp_id] = (
                WEIGHTS["likert"] * l_score +
                WEIGHTS["open"] * o_score +
                WEIGHTS["multi"] * m_score
            )
        
        aggregated[comp_id] = float(np.clip(aggregated[comp_id], 0, 1))
    
    return aggregated


def compute_bloc_scores_advanced(
    competence_scores: Dict[str, float],
    bloc_competences: Dict[str, List[str]],  # bloc_id -> list of comp_ids
    bloc_names: Dict[str, str],
) -> List[Dict]:
    """
    Calcul des scores par bloc avec stratégie top-k.
    
    Au lieu de pénaliser avec la moyenne de toutes les compétences,
    on privilégie les top-k compétences maîtrisées.
    """
    bloc_scores = []
    
    for bloc_id, comp_ids in bloc_competences.items():
        comp_scores_list = [competence_scores.get(cid, 0.0) for cid in comp_ids]
        
        if not comp_scores_list:
            bloc_scores.append({
                "blocId": bloc_id,
                "blocNom": bloc_names.get(bloc_id, bloc_id),
                "score": 0.0,
                "competenceScores": {},
            })
            continue
        
        sorted_scores = sorted(comp_scores_list, reverse=True)
        
        if BLOC_AGGREGATION_STRATEGY == "top_k":
            # Déterminer k
            if BLOC_TOP_K < 1:
                k = max(1, int(len(sorted_scores) * BLOC_TOP_K))
            else:
                k = min(int(BLOC_TOP_K), len(sorted_scores))
            
            top_k_scores = sorted_scores[:k]
            mean_top = float(np.mean(top_k_scores))
            mean_all = float(np.mean(sorted_scores))
            
            # Combiner top-k et all avec poids configurables
            bloc_score = BLOC_WEIGHT_TOP * mean_top + BLOC_WEIGHT_ALL * mean_all
        else:
            bloc_score = float(np.mean(sorted_scores))
        
        # Appliquer le poids du bloc (conforme RNCP)
        bloc_weight = BLOC_WEIGHTS.get(bloc_id, 1.0)
        bloc_score *= bloc_weight
        bloc_score = float(np.clip(bloc_score, 0, 1))
        
        bloc_scores.append({
            "blocId": bloc_id,
            "blocNom": bloc_names.get(bloc_id, bloc_id),
            "score": bloc_score,
            "competenceScores": {cid: competence_scores.get(cid, 0.0) for cid in comp_ids},
        })
    
    return bloc_scores


__all__ = [
    "CalibrationStats",
    "CompetenceEvidence",
    "ScoringDebugInfo",
    "calibrate_similarity_percentile",
    "calibrate_similarity_logistic",
    "score_open_questions_calibrated",
    "aggregate_competence_scores_advanced",
    "compute_bloc_scores_advanced",
]

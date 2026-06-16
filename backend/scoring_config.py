"""
Configuration du système de scoring AISCA.

Ce fichier centralise tous les paramètres de calibration et d'agrégation
pour permettre un ajustement transparent et auditable du scoring.
"""

from typing import Dict

# ====================================================================
# CALIBRATION STATISTIQUE (clé pour des scores discriminants)
# ====================================================================

# Méthode de calibration : "percentile" ou "logistic"
CALIBRATION_METHOD = "percentile"

# Pour percentile scaling : on utilise les percentiles de la distribution
# de similarités observées pour normaliser [P_low, P_high] → [0, 1]
PERCENTILE_LOW = 50   # P50 = médiane (baseline)
PERCENTILE_HIGH = 90  # P90 = bon score

# Pour logistic scaling (alternative) : sigmoid((score - mu) / sigma)
# Ces valeurs sont calculées dynamiquement mais peuvent être override
LOGISTIC_MU = 0.35
LOGISTIC_SIGMA = 0.12

# ====================================================================
# AGRÉGATION PAR COMPÉTENCE (niveau micro)
# ====================================================================

# Stratégie d'agrégation des réponses → compétence
# "max" : prend la meilleure preuve (recommandé pour éviter dilution)
# "mean" : moyenne (ancien comportement, trop pénalisant)
# "weighted_mean" : moyenne pondérée par longueur/qualité
COMPETENCE_AGGREGATION_STRATEGY = "weighted_mean"

# Poids par source de données (Likert/Open/Multi)
# Total doit être = 1.0 pour cohérence
WEIGHTS = {
    "likert": 0.25,    # Auto-évaluation (subjectif mais utile)
    "open": 0.35,      # Réponses ouvertes (preuve sémantique forte)
    "multi": 0.40,     # Choix multiples (preuves explicites)
}

# Seuil minimal de similarité pour considérer une réponse ouverte pertinente
MIN_SIMILARITY_THRESHOLD = 0.15  # Filtrer le bruit

# Longueur minimale de texte ouvert pour être considéré (en mots)
MIN_TEXT_LENGTH = 5

# ====================================================================
# AGRÉGATION PAR BLOC (niveau macro)
# ====================================================================

# Stratégie d'agrégation bloc : 
# "top_k" : moyenne des k meilleures compétences
# "weighted_coverage" : pondéré par taux de couverture
BLOC_AGGREGATION_STRATEGY = "top_k"

# Nombre de compétences top à considérer (ou % si < 1)
BLOC_TOP_K = 3  # ou 0.3 pour 30% des compétences

# Poids entre "toutes compétences" vs "top compétences"
# Recommandé : privilégier top_k pour éviter pénalité
BLOC_WEIGHT_ALL = 0.3   # Poids de la moyenne totale
BLOC_WEIGHT_TOP = 0.7   # Poids de la moyenne top-k

# Poids des blocs (appliqué multiplicativement au score bloc)
# Conforme RNCP : tous égaux ou légèrement ajustés
BLOC_WEIGHTS: Dict[str, float] = {
    "B1": 1.0,  # Data Analyst
    "B2": 1.0,  # Data Scientist
    "B3": 1.0,  # NLP Specialist
    "B4": 1.0,  # Data Engineer
    "B5": 1.0,  # AI Engineer
}

# ====================================================================
# RECOMMANDATION MÉTIERS
# ====================================================================

# Poids entre score bloc et couverture compétences
RECO_WEIGHT_BLOC = 0.55
RECO_WEIGHT_COVERAGE = 0.45

# Bonus/malus si bloc dominant aligné avec métier
RECO_BONUS_ALIGNED = 1.12   # +12% si aligné
RECO_MALUS_MISALIGNED = 0.92  # -8% si pas aligné

# Pénalité si couverture < seuil métier
RECO_PENALTY_RATIO_MIN = 0.40  # Plancher de la pénalité

# Seuils de compatibilité (affichage)
COMPAT_EXCELLENT = 0.60
COMPAT_BONNE = 0.45
COMPAT_MOYENNE = 0.30

# ====================================================================
# DEBUG & TRANSPARENCE
# ====================================================================

# Activer le mode debug (affiche stats de calibration)
DEBUG_MODE = True

# Nombre de preuves à afficher par compétence dans le debug
DEBUG_TOP_EVIDENCES = 3

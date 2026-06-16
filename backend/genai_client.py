"""
Client GenAI pour AISCA.

Utilise Gemini 2.5 Flash (API externe gratuite) avec caching JSON automatique.
Fallback vers Flan-T5 local si GEMINI_API_KEY n'est pas définie.

Contraintes de la consigne respectées :
- 1 seul appel pour le plan de progression (EF4.2)
- 1 seul appel pour la bio (EF4.3)
- Caching automatique JSON (évite les appels redondants)
- Appels strictement limités (conditionnels)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# Charger .env depuis la racine du projet (si présent)
_root = Path(__file__).resolve().parents[1]
load_dotenv(_root / ".env")

logger = logging.getLogger(__name__)

CACHE_FILE = Path.home() / ".cache" / "aisca" / "genai_cache.json"
CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)

GEMINI_MODEL = "gemini-2.5-flash"


# -------------------------------------------------------
# Cache JSON local
# -------------------------------------------------------

def _load_cache() -> dict:
    """Charge le cache JSON depuis le disque."""
    try:
        if CACHE_FILE.exists():
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_cache(cache: dict) -> None:
    """Sauvegarde le cache JSON sur le disque."""
    try:
        CACHE_FILE.write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except Exception as exc:
        logger.warning("Impossible de sauvegarder le cache GenAI : %s", exc)


def _cache_key(prompt: str) -> str:
    """Génère une clé unique pour un prompt."""
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


# -------------------------------------------------------
# Appel Gemini avec caching
# -------------------------------------------------------

def call_gemini(prompt: str, max_tokens: int = 500) -> Optional[str]:
    """
    Appel unique à Gemini 2.5 Flash avec caching automatique.

    - Vérifie d'abord le cache local (évite l'appel si déjà connu).
    - Appelle l'API uniquement si la réponse est absente du cache.
    - Sauvegarde la réponse dans le cache pour réutilisation future.
    - Retourne None si la clé API est absente ou en cas d'erreur.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        logger.info("GEMINI_API_KEY non définie — mode local (Flan-T5).")
        return None

    # Vérifier le cache avant tout appel API
    cache = _load_cache()
    key = _cache_key(prompt)
    if key in cache:
        logger.info("Réponse GenAI trouvée en cache (pas d'appel API).")
        return cache[key]

    try:
        from google import genai  # noqa: PLC0415

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "max_output_tokens": max_tokens,
                "temperature": 0.4,
                "thinking_config": {"thinking_budget": 0},
            },
        )
        text = response.text.strip()

        if not text:
            logger.warning("Gemini a retourné une réponse vide.")
            return None

        # Mettre en cache pour éviter les appels futurs identiques
        cache[key] = text
        _save_cache(cache)
        logger.info("Réponse Gemini obtenue et mise en cache.")
        return text

    except Exception as exc:
        logger.warning("Erreur Gemini API (%s) — fallback local.", exc)
        return None


def enrich_short_input(text: str, context: str = "") -> Optional[str]:
    """
    EF4.1 — Enrichit un texte utilisateur trop court (< 5 mots) via Gemini.

    Appelé conditionnellement : uniquement si le texte est jugé trop court.
    Retourne None si Gemini n'est pas disponible.
    """
    words = text.strip().split()
    if len(words) >= 5:
        return None  # Pas besoin d'enrichissement

    if not text.strip():
        return None

    prompt = (
        f"Contexte : outil d'évaluation de compétences Data & IA.\n"
        f"L'utilisateur a écrit : « {text} »\n"
        f"C'est trop court pour l'analyse sémantique.\n"
        f"Reformule en 2-3 phrases techniques précises en français, "
        f"sans inventer de compétences, en restant fidèle au sens original.\n"
        f"Réponse (texte brut uniquement, pas de liste) :"
    )
    return call_gemini(prompt, max_tokens=120)


# -------------------------------------------------------
# Utilitaires
# -------------------------------------------------------

def is_gemini_available() -> bool:
    """Vérifie si la clé API Gemini est configurée."""
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def get_cache_stats() -> dict:
    """Retourne les statistiques du cache GenAI."""
    cache = _load_cache()
    return {
        "entries": len(cache),
        "path": str(CACHE_FILE),
        "size_kb": round(CACHE_FILE.stat().st_size / 1024, 1) if CACHE_FILE.exists() else 0,
    }


def clear_cache() -> int:
    """Vide le cache GenAI. Retourne le nombre d'entrées supprimées."""
    cache = _load_cache()
    n = len(cache)
    _save_cache({})
    return n


__all__ = [
    "call_gemini",
    "enrich_short_input",
    "is_gemini_available",
    "get_cache_stats",
    "clear_cache",
]

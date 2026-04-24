"""
translation.py — Traduction de texte via deep-translator (hors-ligne possible).

Utilise la bibliothèque `deep-translator` qui permet d'appeler
Google Translate gratuitement sans clé API.
"""

import logging
import time
from typing import Optional

logger = logging.getLogger(__name__)


class Translator:
    """
    Traducteur de texte utilisant deep-translator (Google Translate libre).

    Gère un cache simple pour éviter de retraduite des textes identiques
    et réduire les appels réseau.
    """

    def __init__(self, source: str = "auto", target: str = "fr"):
        """
        Initialise le traducteur.

        Args:
            source: Langue source ('auto' pour détection automatique).
            target: Langue cible (code ISO 639-1 ex. 'fr', 'en', 'ar').
        """
        self.source = source
        self.target = target
        self._cache: dict = {}          # cache {texte_original: traduction}
        self._last_call  = 0.0          # timestamp du dernier appel API
        self._min_delay  = 0.5          # délai minimum entre requêtes (s)
        self._enabled    = True         # peut être désactivé si pas de réseau

        self._init_translator()

    def _init_translator(self) -> None:
        """Vérifie que deep-translator est disponible."""
        try:
            from deep_translator import GoogleTranslator
            # Test rapide de connexion
            GoogleTranslator(source="en", target="fr").translate("hello")
            logger.info(f"Traducteur initialisé : {self.source} -> {self.target}")
        except ImportError:
            logger.error("deep-translator non installé. 'pip install deep-translator'")
            self._enabled = False
        except Exception as e:
            logger.warning(f"Traducteur initialisé (mode hors-ligne) : {e}")
            self._enabled = False

    # ------------------------------------------------------------------ #
    #  Traduction                                                           #
    # ------------------------------------------------------------------ #

    def translate(self, text: str,
                  source: Optional[str] = None,
                  target: Optional[str] = None) -> str:
        """
        Traduit un texte vers la langue cible.

        Args:
            text:   Texte à traduire.
            source: Langue source (remplace l'instance si fourni).
            target: Langue cible (remplace l'instance si fourni).

        Returns:
            Texte traduit, ou texte original en cas d'échec.
        """
        if not text or not text.strip():
            return text

        src = source or self.source
        tgt = target or self.target

        # Ne pas traduire si même langue
        if src == tgt and src != "auto":
            return text

        # Vérification du cache
        cache_key = f"{src}|{tgt}|{text[:200]}"
        if cache_key in self._cache:
            logger.debug("Traduction depuis le cache.")
            return self._cache[cache_key]

        if not self._enabled:
            logger.warning("Traduction impossible : service non disponible.")
            return text

        # Respect du délai minimum entre requêtes
        elapsed = time.time() - self._last_call
        if elapsed < self._min_delay:
            time.sleep(self._min_delay - elapsed)

        try:
            from deep_translator import GoogleTranslator

            # Limite la longueur (Google Translate max ≈ 5000 char)
            text_chunk = text[:4500]

            translator = GoogleTranslator(source=src, target=tgt)
            result = translator.translate(text_chunk)
            self._last_call = time.time()

            if result:
                self._cache[cache_key] = result
                logger.info(
                    f"Traduit ({src}->{tgt}) : "
                    f"'{text_chunk[:40]}...' -> '{result[:40]}...'"
                )
                return result
            return text

        except Exception as e:
            logger.error(f"Erreur traduction : {e}")
            self._enabled = False  # Désactive pour éviter les erreurs répétées
            return text

    def translate_chunks(self, text: str, max_len: int = 4000,
                         target: Optional[str] = None) -> str:
        """
        Traduit un texte long en le découpant en morceaux.

        Args:
            text:    Texte long à traduire.
            max_len: Longueur maximale par morceau.
            target:  Langue cible.

        Returns:
            Texte traduit complet.
        """
        if len(text) <= max_len:
            return self.translate(text, target=target)

        # Découpage par phrases (point + espace)
        sentences = text.split(". ")
        chunks    = []
        current   = ""

        for sentence in sentences:
            if len(current) + len(sentence) < max_len:
                current += sentence + ". "
            else:
                if current:
                    chunks.append(current.strip())
                current = sentence + ". "
        if current:
            chunks.append(current.strip())

        translated_parts = []
        for chunk in chunks:
            translated_parts.append(self.translate(chunk, target=target))

        return " ".join(translated_parts)

    # ------------------------------------------------------------------ #
    #  Utilitaires                                                          #
    # ------------------------------------------------------------------ #

    def detect_language(self, text: str) -> Optional[str]:
        """
        Tente de détecter la langue d'un texte.

        Args:
            text: Texte dont on veut détecter la langue.

        Returns:
            Code langue ISO (ex. 'fr'), ou None.
        """
        try:
            from deep_translator import GoogleTranslator
            detected = GoogleTranslator(source="auto", target="en").detect(text)
            return detected
        except Exception as e:
            logger.debug(f"Détection langue échouée : {e}")
            return None

    def set_target(self, lang: str) -> None:
        """Change la langue cible."""
        self.target = lang
        self._cache.clear()
        logger.info(f"Langue cible changée : {lang}")

    def set_source(self, lang: str) -> None:
        """Change la langue source ('auto' pour détection)."""
        self.source = lang
        self._cache.clear()

    def clear_cache(self) -> None:
        """Vide le cache de traduction."""
        self._cache.clear()
        logger.info("Cache de traduction vidé.")

    def get_supported_languages(self) -> dict:
        """
        Retourne les langues supportées par Google Translate.

        Returns:
            Dictionnaire {code: nom} des langues.
        """
        try:
            from deep_translator import GoogleTranslator
            return GoogleTranslator().get_supported_languages(as_dict=True)
        except Exception as e:
            logger.error(f"Impossible de récupérer les langues : {e}")
            # Retourne un sous-ensemble courant
            return {
                "fr": "french",    "en": "english",
                "ar": "arabic",    "es": "spanish",
                "de": "german",    "it": "italian",
                "pt": "portuguese","zh": "chinese (simplified)",
                "ru": "russian",   "ja": "japanese",
            }

    @property
    def is_available(self) -> bool:
        """Retourne True si le service de traduction est disponible."""
        return self._enabled


# ------------------------------------------------------------------ #
#  Test standalone                                                      #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tr = Translator(source="auto", target="fr")

    tests = [
        "Hello, how are you?",
        "The chair is near the door.",
        "Warning: obstacle detected ahead.",
    ]

    for t in tests:
        result = tr.translate(t)
        print(f"EN: {t}")
        print(f"FR: {result}\n")

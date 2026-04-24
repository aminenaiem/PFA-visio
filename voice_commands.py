"""
voice_commands.py — Commandes vocales pour contrôler Vision Assistant.

Commandes reconnues (en français) :
  "lire texte"       → lance OCR immédiat
  "décrire scène"    → description complète
  "traduire"         → active/désactive la traduction
  "guidage"          → active/désactive le guidage
  "urgence"          → bouton d'urgence
  "aller à [lieu]"   → navigation vers un lieu
  "sauvegarder"      → sauvegarde la position actuelle
  "plus rapide"      → augmente la vitesse TTS
  "plus lent"        → réduit la vitesse TTS
  "arrêter"          → arrête l'application

Dépendances :
    pip install SpeechRecognition pyaudio
    (pyaudio sur Windows : pip install pipwin && pipwin install pyaudio)
"""

import threading
import logging
import time
import re
from typing import Dict, Callable, Optional, List

logger = logging.getLogger(__name__)

try:
    import speech_recognition as sr
    SR_AVAILABLE = True
    logger.info("SpeechRecognition disponible.")
except ImportError:
    SR_AVAILABLE = False
    logger.warning("SpeechRecognition non installé. pip install SpeechRecognition pyaudio")


# ── Carte des commandes vocales ───────────────────────────────────────
# {pattern_regex: action_name}
COMMAND_PATTERNS = {
    r"lire.*(texte|écran|panneau)":          "ocr_now",
    r"(décrire|décris).*(scène|environs?)":  "describe_scene",
    r"(activer|désactiver).*(traduction)":   "toggle_translation",
    r"(activer|désactiver).*(guidage|guide)":"toggle_guidance",
    r"(activer|désactiver).*ocr":            "toggle_ocr",
    r"urgence|au secours|help":              "emergency",
    r"aller.*(à|vers)\s+(.+)":              "navigate_to",   # groupe 2 = destination
    r"sauvegarder.*(position|lieu|ici)":    "save_position",
    r"(plus\s+rapide|accélérer)":           "speed_up",
    r"(plus\s+lent|ralentir)":             "slow_down",
    r"(arrêter|quitter|stopper)":          "quit",
    r"statut|état":                        "status",
    r"(lieux|destinations)\s*(disponibles)?": "list_places",
    r"reconnaître.*(personne|visage)":     "recognize_face",
    r"enregistrer.*(personne|visage)\s+(.+)": "register_face",
}


class VoiceCommandListener:
    """
    Écoute le microphone et détecte les commandes vocales.

    Utilise la bibliothèque SpeechRecognition avec Google STT (en ligne)
    ou Sphinx (hors ligne, moins précis).
    """

    def __init__(self,
                 callbacks: Dict[str, Callable],
                 language: str = "fr-FR",
                 use_offline: bool = False):
        """
        Args:
            callbacks:    Dict {action_name: callable} des actions à déclencher.
            language:     Code langue pour la reconnaissance ("fr-FR", "en-US").
            use_offline:  Si True, utilise PocketSphinx (hors ligne, moins précis).
        """
        self.callbacks   = callbacks
        self.language    = language
        self.use_offline = use_offline
        self.available   = SR_AVAILABLE

        self._running    = False
        self._thread     = None
        self._recognizer = None
        self._microphone = None

        if SR_AVAILABLE:
            self._recognizer = sr.Recognizer()
            self._recognizer.energy_threshold        = 3000
            self._recognizer.dynamic_energy_threshold= True
            self._recognizer.pause_threshold         = 0.8

    # ------------------------------------------------------------------ #
    #  Démarrage / Arrêt                                                    #
    # ------------------------------------------------------------------ #

    def start(self) -> bool:
        """Démarre l'écoute des commandes vocales dans un thread."""
        if not self.available:
            logger.warning("SpeechRecognition non disponible.")
            return False

        try:
            self._microphone = sr.Microphone()
            # Calibration du bruit ambiant
            with self._microphone as source:
                logger.info("Calibration microphone (2 s)...")
                self._recognizer.adjust_for_ambient_noise(source, duration=2)
            logger.info("Microphone calibré.")
        except Exception as e:
            logger.error(f"Erreur microphone : {e}")
            return False

        self._running = True
        self._thread  = threading.Thread(
            target=self._listen_loop, name="VoiceCmd", daemon=True
        )
        self._thread.start()
        logger.info(f"Écoute des commandes vocales démarrée ({self.language}).")
        return True

    def stop(self) -> None:
        """Arrête l'écoute."""
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3)
        logger.info("Écoute des commandes vocales arrêtée.")

    # ------------------------------------------------------------------ #
    #  Boucle d'écoute                                                      #
    # ------------------------------------------------------------------ #

    def _listen_loop(self) -> None:
        """Boucle principale d'écoute microphone."""
        while self._running:
            try:
                with self._microphone as source:
                    audio = self._recognizer.listen(
                        source,
                        timeout=5,
                        phrase_time_limit=5
                    )

                text = self._recognize(audio)
                if text:
                    logger.info(f"Commande vocale reçue : '{text}'")
                    self._process(text.lower().strip())

            except sr.WaitTimeoutError:
                continue   # Timeout normal — personne n'a parlé
            except Exception as e:
                if self._running:
                    logger.debug(f"Écoute : {e}")
                time.sleep(0.5)

    def _recognize(self, audio) -> Optional[str]:
        """Transcrit l'audio en texte."""
        try:
            if self.use_offline:
                # PocketSphinx hors-ligne
                return self._recognizer.recognize_sphinx(audio, language="fr-FR")
            else:
                # Google STT (nécessite Internet)
                return self._recognizer.recognize_google(audio, language=self.language)
        except sr.UnknownValueError:
            return None   # Parole non comprise
        except sr.RequestError as e:
            logger.warning(f"STT erreur réseau : {e}")
            return None
        except Exception as e:
            logger.debug(f"Reconnaissance : {e}")
            return None

    # ------------------------------------------------------------------ #
    #  Traitement des commandes                                              #
    # ------------------------------------------------------------------ #

    def _process(self, text: str) -> None:
        """
        Cherche une commande correspondant au texte reconnu.

        Args:
            text: Texte reconnu (en minuscules).
        """
        for pattern, action in COMMAND_PATTERNS.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                logger.info(f"Commande : '{action}'")

                # Actions avec paramètre extrait du texte
                if action == "navigate_to" and match.lastindex and match.lastindex >= 2:
                    destination = match.group(match.lastindex).strip()
                    self._call(action, destination)
                elif action == "register_face" and match.lastindex and match.lastindex >= 2:
                    name = match.group(match.lastindex).strip()
                    self._call(action, name)
                else:
                    self._call(action)
                return   # Une seule commande par phrase

    def _call(self, action: str, *args) -> None:
        """Appelle le callback associé à l'action."""
        cb = self.callbacks.get(action)
        if cb:
            try:
                cb(*args)
            except Exception as e:
                logger.error(f"Erreur callback '{action}' : {e}")
        else:
            logger.debug(f"Action '{action}' sans callback enregistré.")

    # ------------------------------------------------------------------ #
    #  Commande manuelle (test)                                              #
    # ------------------------------------------------------------------ #

    def process_text(self, text: str) -> None:
        """
        Traite une commande texte (utile pour les tests sans microphone).

        Args:
            text: Texte de la commande.
        """
        self._process(text.lower().strip())

    def list_commands(self) -> List[str]:
        """Retourne la liste des commandes disponibles."""
        return [
            "Lire texte",
            "Décrire scène",
            "Activer/Désactiver traduction",
            "Activer/Désactiver guidage",
            "Activer/Désactiver OCR",
            "Urgence",
            "Aller à [lieu]",
            "Sauvegarder position",
            "Plus rapide / Plus lent",
            "Statut",
            "Lieux disponibles",
            "Reconnaître personne",
            "Enregistrer personne [nom]",
            "Arrêter",
        ]

    @property
    def is_running(self) -> bool:
        return self._running and self.available

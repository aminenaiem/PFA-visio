"""
audio.py — Détection de sons spécifiques en temps réel.

Détecte :
  - Sons forts / pics de volume (klaxon, alarme, cri)
  - Sons périodiques (alarme de recul)
  - Ambiance générale (silence, bruyant)

Dépendances :
    pip install sounddevice numpy scipy
"""

import threading
import logging
import time
import queue
from typing import Optional, Callable
from collections import deque

logger = logging.getLogger(__name__)

try:
    import sounddevice as sd
    import numpy as np
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    logger.warning("sounddevice non installé. Audio désactivé. pip install sounddevice")


# Seuils de détection
LOUD_THRESHOLD    = 0.35   # Amplitude normalisée (0–1) → son fort
SUDDEN_THRESHOLD  = 0.25   # Pic soudain (augmentation rapide)
SAMPLE_RATE       = 16000  # Hz
BLOCK_SIZE        = 1024   # Échantillons par bloc

# Types de sons et leurs messages vocaux
SOUND_EVENTS = {
    "loud":   "Son fort détecté !",
    "sudden": "Bruit soudain !",
    "alarm":  "Alarme détectée !",
    "horn":   "Klaxon possible !",
}


class AudioDetector:
    """
    Capture le microphone et détecte les sons dangereux ou importants.
    """

    def __init__(self,
                 on_sound: Optional[Callable] = None,
                 loud_threshold:   float = LOUD_THRESHOLD,
                 sudden_threshold: float = SUDDEN_THRESHOLD,
                 cooldown:         float = 3.0):
        """
        Args:
            on_sound:         Callback(event_type: str, message: str).
            loud_threshold:   Seuil d'amplitude pour "son fort".
            sudden_threshold: Seuil pour "pic soudain".
            cooldown:         Délai min entre deux alertes (s).
        """
        self.on_sound         = on_sound
        self.loud_threshold   = loud_threshold
        self.sudden_threshold = sudden_threshold
        self.cooldown         = cooldown
        self.available        = AUDIO_AVAILABLE

        self._running         = False
        self._stream          = None
        self._last_event      = 0.0
        self._level_history   = deque(maxlen=20)   # Historique des niveaux

    def start(self) -> bool:
        """Démarre la capture microphone."""
        if not self.available:
            return False
        try:
            self._running = True
            self._stream  = sd.InputStream(
                samplerate = SAMPLE_RATE,
                channels   = 1,
                blocksize  = BLOCK_SIZE,
                dtype      = "float32",
                callback   = self._callback,
            )
            self._stream.start()
            logger.info("Détection audio démarrée.")
            return True
        except Exception as e:
            logger.error(f"Erreur démarrage audio : {e}")
            self._running = False
            return False

    def stop(self) -> None:
        """Arrête la capture microphone."""
        self._running = False
        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
        logger.info("Détection audio arrêtée.")

    def _callback(self, indata, frames, time_info, status) -> None:
        """Appelé à chaque bloc audio par sounddevice."""
        if not self._running:
            return

        # Niveau RMS (énergie du signal)
        level = float(np.sqrt(np.mean(indata ** 2)))
        self._level_history.append(level)

        now = time.time()
        if (now - self._last_event) < self.cooldown:
            return

        # Détection son fort
        if level > self.loud_threshold:
            event = self._classify(level)
            self._last_event = now
            if self.on_sound:
                self.on_sound(event, SOUND_EVENTS.get(event, "Son détecté"))

        # Détection pic soudain
        elif len(self._level_history) >= 5:
            recent_avg = sum(list(self._level_history)[:-3]) / max(len(self._level_history) - 3, 1)
            if level > recent_avg + self.sudden_threshold and level > 0.1:
                self._last_event = now
                if self.on_sound:
                    self.on_sound("sudden", SOUND_EVENTS["sudden"])

    def _classify(self, level: float) -> str:
        """Tente de classifier le type de son selon le niveau."""
        if level > 0.7:
            return "alarm"
        elif level > 0.5:
            return "horn"
        else:
            return "loud"

    def get_current_level(self) -> float:
        """Retourne le niveau sonore actuel (0–1)."""
        if self._level_history:
            return self._level_history[-1]
        return 0.0

    @property
    def is_running(self) -> bool:
        return self._running and self.available

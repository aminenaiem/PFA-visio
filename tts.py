"""
tts.py — Synthèse vocale Windows via PowerShell persistant.

Architecture :
  - Un seul processus PowerShell ouvert au démarrage
  - SAPI initialisé une seule fois dans ce processus
  - Chaque phrase est envoyée via stdin → résultat lu via stdout
  - Zéro problème de thread COM, zéro délai de démarrage par phrase
  - Queue FIFO simple pour enchaîner les phrases dans l'ordre
"""

import subprocess
import threading
import queue
import logging
import time
import re
import sys
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Vitesse SAPI selon la priorité (ajout à la vitesse de base)
# SAPI rate : -10 (très lent) à +10 (très rapide), 0 = normal
RATE_OFFSET = {
    "danger":  +2,
    "warning": +1,
    "info":     0,
    "scene":   -2,
    "system":  -1,
}

# Pause après chaque phrase (secondes)
PAUSE_AFTER = {
    "danger":  0.1,
    "warning": 0.1,
    "info":    0.1,
    "scene":   0.2,
    "system":  0.05,
}


@dataclass
class TTSMessage:
    text:     str
    priority: str = "info"


class TTSEngine:
    """
    Moteur TTS basé sur un processus PowerShell persistant.

    Pourquoi cette approche ?
      - pyttsx3 + win32com ont des problèmes de threading COM sur Windows
      - Lancer un nouveau PowerShell par phrase ajoute ~500ms de délai
      - Un PowerShell persistant = SAPI initialisé une fois, réutilisé indéfiniment
    """

    def __init__(self,
                 lang:        str   = "fr",
                 rate:        int   = 0,
                 volume:      float = 1.0,
                 voice_index: int   = 0):
        """
        Args:
            lang:        Code langue ('fr', 'en').
            rate:        Vitesse SAPI : -10 (lent) à +10 (rapide). 0 = normal.
            volume:      Volume : 0.0 à 1.0.
            voice_index: Index de la voix (voir list_voices).
        """
        self.lang        = lang
        self.rate        = max(-10, min(10, rate))
        self.volume      = max(0.0, min(1.0, volume))
        self.voice_index = voice_index

        self._queue  = queue.Queue()        # File FIFO simple
        self._stop   = threading.Event()
        self._ready  = threading.Event()
        self._ps     = None                 # Processus PowerShell persistant
        self._lock   = threading.Lock()     # Protège l'accès au processus

        self._thread = threading.Thread(
            target=self._worker, name="TTS-Worker", daemon=True
        )
        self._thread.start()

        # Attend que PowerShell soit prêt (max 10 s)
        if self._ready.wait(timeout=10):
            logger.info("TTS prêt.")
        else:
            logger.error("TTS : PowerShell n'a pas répondu dans les 10 secondes.")

    # ------------------------------------------------------------------ #
    #  Démarrage du processus PowerShell                                   #
    # ------------------------------------------------------------------ #

    def _start_powershell(self) -> bool:
        """
        Lance un processus PowerShell persistant et initialise SAPI.

        Le script PowerShell reste ouvert et lit les commandes depuis stdin.
        Chaque commande se termine par `Write-Output DONE` pour signaler la fin.

        Returns:
            True si PowerShell est prêt.
        """
        # Script d'initialisation SAPI
        # On choisit la voix française si disponible
        lang_keywords = {
            "fr": ["Hortense", "Paul", "French", "Français"],
            "en": ["Zira", "David", "Hazel", "English"],
        }.get(self.lang, [self.lang])

        vol_int  = int(self.volume * 100)
        kw_list  = ", ".join(f'"{k}"' for k in lang_keywords)

        init_script = f"""
Add-Type -AssemblyName System.Speech
$global:synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$global:synth.Rate   = {self.rate}
$global:synth.Volume = {vol_int}

# Cherche une voix dans la langue demandée
$keywords = @({kw_list})
$voices = $global:synth.GetInstalledVoices()
foreach ($v in $voices) {{
    $name = $v.VoiceInfo.Name
    Write-Host "Voix disponible : $name"
    foreach ($kw in $keywords) {{
        if ($name -like "*$kw*") {{
            $global:synth.SelectVoice($name)
            Write-Host "Voix selectionnee : $name"
            break
        }}
    }}
}}

Write-Output READY
"""
        try:
            self._ps = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive",
                 "-ExecutionPolicy", "Bypass", "-Command", "-"],
                stdin =subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text  =True,
                encoding="utf-8",
                errors="replace",
            )

            # Envoie le script d'initialisation
            self._ps.stdin.write(init_script + "\n")
            self._ps.stdin.flush()

            # Attend "READY"
            deadline = time.time() + 10
            while time.time() < deadline:
                line = self._ps.stdout.readline().strip()
                if line:
                    logger.info(f"PS init: {line}")
                if line == "READY":
                    return True

            logger.error("PowerShell n'a pas envoyé READY.")
            return False

        except FileNotFoundError:
            logger.error("PowerShell introuvable sur ce système.")
            return False
        except Exception as e:
            logger.error(f"Erreur démarrage PowerShell : {e}")
            return False

    # ------------------------------------------------------------------ #
    #  Thread worker                                                        #
    # ------------------------------------------------------------------ #

    def _worker(self) -> None:
        """Thread dédié TTS — démarre PowerShell puis consomme la file."""

        # Tente de démarrer PowerShell
        ok = self._start_powershell()
        self._ready.set()

        if not ok:
            logger.error("TTS désactivé : PowerShell indisponible.")
            return

        # Boucle de consommation
        while not self._stop.is_set():
            try:
                msg: TTSMessage = self._queue.get(timeout=0.3)
                self._say(msg)
                self._queue.task_done()
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Worker TTS erreur : {e}")

    # ------------------------------------------------------------------ #
    #  Prononciation                                                        #
    # ------------------------------------------------------------------ #

    def _say(self, msg: TTSMessage) -> None:
        """
        Envoie une commande Speak à PowerShell et attend DONE.

        La commande est bloquante : elle ne retourne que quand
        PowerShell a fini de prononcer la phrase.
        """
        if not self._ps or self._ps.poll() is not None:
            logger.warning("TTS : processus PowerShell mort, tentative de relance...")
            self._start_powershell()
            return

        # Nettoie le texte
        text       = self._clean(msg.text)
        rate_final = max(-10, min(10, self.rate + RATE_OFFSET.get(msg.priority, 0)))

        # Commande PS : change le rate, parle, envoie DONE
        cmd = (
            f"$global:synth.Rate = {rate_final}; "
            f"$global:synth.Speak('{text}'); "
            f"Write-Output DONE\n"
        )

        try:
            with self._lock:
                self._ps.stdin.write(cmd)
                self._ps.stdin.flush()

                # Lit jusqu'à "DONE" (bloquant)
                deadline = time.time() + 60   # max 60 s pour une phrase
                while time.time() < deadline:
                    line = self._ps.stdout.readline().strip()
                    if line == "DONE":
                        break
                    if line:
                        logger.debug(f"PS: {line}")

        except BrokenPipeError:
            logger.error("TTS : pipe PowerShell cassé.")
            self._start_powershell()
        except Exception as e:
            logger.error(f"TTS _say erreur : {e}")

        # Pause naturelle entre les phrases
        pause = PAUSE_AFTER.get(msg.priority, 0.1)
        if pause > 0:
            time.sleep(pause)

    def _clean(self, text: str) -> str:
        """Nettoie le texte et échappe les caractères PowerShell."""
        t = text.strip()
        # Remplacements phonétiques
        for pat, repl in [
            (r'↓', 'approche'), (r'↑', 'recul'), (r'━', ''),
            (r'%', ' pour cent'), (r'\bOCR\b', 'O C R'),
            (r'\bTTS\b', 'T T S'), (r'[_\[\]{}|\\<>]', ' '),
        ]:
            t = re.sub(pat, repl, t, flags=re.IGNORECASE)

        # Échappe les guillemets simples (important pour PowerShell !)
        t = t.replace("'", " ").replace('"', ' ').replace('\n', ' ')
        t = re.sub(r'\s+', ' ', t).strip()

        # Ponctuation finale
        if t and t[-1] not in '.!?':
            t += '.'
        return t

    # ------------------------------------------------------------------ #
    #  API publique                                                         #
    # ------------------------------------------------------------------ #

    def speak(self, text: str, priority: str = "info") -> None:
        """
        Ajoute un message à la file de lecture.

        Les messages sont lus dans l'ordre (FIFO).
        Pour interrompre immédiatement, utilisez speak_now().

        Args:
            text:     Texte à prononcer.
            priority: "danger" | "warning" | "info" | "scene" | "system"
        """
        if not text or not text.strip():
            return
        self._queue.put(TTSMessage(text=text, priority=priority))
        logger.info(f"[TTS/{priority}] {text[:80]}")

    def speak_now(self, text: str, priority: str = "danger") -> None:
        """
        Vide la file et prononce immédiatement.
        Utilisé pour les alertes urgentes.

        Args:
            text:     Texte urgent à prononcer.
            priority: Priorité (défaut : "danger").
        """
        self.clear_queue()
        self._queue.put(TTSMessage(text=text, priority=priority))
        logger.info(f"[TTS/NOW] {text[:80]}")

    def speak_scene(self, text: str) -> None:
        """Prononce une description de scène (voix lente, posée)."""
        self.speak(text, priority="scene")

    def test_voice(self) -> None:
        """Teste les 3 niveaux de priorité vocale dans l'ordre."""
        self.speak("Bonjour. Je suis votre assistant visuel.", "info")
        self.speak("Attention. Une chaise proche devant vous.", "warning")
        self.speak("Danger ! Véhicule très proche !", "danger")

    # ------------------------------------------------------------------ #
    #  Contrôle vitesse / volume                                            #
    # ------------------------------------------------------------------ #

    def set_rate(self, rate: int) -> None:
        """
        Change la vitesse de base.

        Args:
            rate: Entre -10 (très lent) et +10 (très rapide). 0 = normal.
        """
        self.rate = max(-10, min(10, rate))
        logger.info(f"Vitesse TTS : {self.rate}")

    def speed_up(self, delta: int = 1) -> None:
        """Augmente la vitesse d'un cran."""
        self.set_rate(self.rate + delta)
        self.speak(f"Vitesse augmentée.", "system")

    def slow_down(self, delta: int = 1) -> None:
        """Réduit la vitesse d'un cran."""
        self.set_rate(self.rate - delta)
        self.speak(f"Vitesse réduite.", "system")

    def set_volume(self, vol: float) -> None:
        """Change le volume (0.0 à 1.0)."""
        self.volume = max(0.0, min(1.0, vol))
        if self._ps and self._ps.poll() is None:
            cmd = f"$global:synth.Volume = {int(self.volume * 100)}; Write-Output DONE\n"
            try:
                with self._lock:
                    self._ps.stdin.write(cmd)
                    self._ps.stdin.flush()
                    deadline = time.time() + 5
                    while time.time() < deadline:
                        if self._ps.stdout.readline().strip() == "DONE":
                            break
            except Exception:
                pass

    # ------------------------------------------------------------------ #
    #  Gestion des voix                                                     #
    # ------------------------------------------------------------------ #

    def list_voices(self) -> list:
        """Retourne la liste des voix SAPI installées."""
        self._ready.wait(timeout=10)
        if not self._ps or self._ps.poll() is not None:
            return []

        cmd = (
            "$global:synth.GetInstalledVoices() | "
            "ForEach-Object { $_.VoiceInfo.Name }; "
            "Write-Output DONE\n"
        )
        voices = []
        try:
            with self._lock:
                self._ps.stdin.write(cmd)
                self._ps.stdin.flush()
                idx      = 0
                deadline = time.time() + 5
                while time.time() < deadline:
                    line = self._ps.stdout.readline().strip()
                    if line == "DONE":
                        break
                    if line:
                        voices.append({"index": idx, "name": line})
                        idx += 1
        except Exception as e:
            logger.error(f"list_voices : {e}")
        return voices

    def set_voice_by_name(self, name_fragment: str) -> bool:
        """
        Change la voix en cherchant un fragment de nom.

        Args:
            name_fragment: Partie du nom (ex. "Hortense", "Paul", "Zira").

        Returns:
            True si la voix a été trouvée et sélectionnée.
        """
        voices = self.list_voices()
        for v in voices:
            if name_fragment.lower() in v["name"].lower():
                cmd = f"$global:synth.SelectVoice('{v['name']}'); Write-Output DONE\n"
                try:
                    with self._lock:
                        self._ps.stdin.write(cmd)
                        self._ps.stdin.flush()
                        deadline = time.time() + 5
                        while time.time() < deadline:
                            if self._ps.stdout.readline().strip() == "DONE":
                                break
                    self.speak(f"Voix changée.", "system")
                    logger.info(f"Voix : {v['name']}")
                    return True
                except Exception as e:
                    logger.error(f"set_voice : {e}")
        logger.warning(f"Voix '{name_fragment}' introuvable.")
        return False

    def set_voice_by_index(self, index: int) -> bool:
        """Change la voix par son index."""
        voices = self.list_voices()
        if 0 <= index < len(voices):
            return self.set_voice_by_name(voices[index]["name"])
        return False

    # ------------------------------------------------------------------ #
    #  File et arrêt                                                        #
    # ------------------------------------------------------------------ #

    def clear_queue(self) -> None:
        """Vide la file d'attente."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except queue.Empty:
                break

    @property
    def is_busy(self) -> bool:
        """True si des messages attendent dans la file."""
        return not self._queue.empty()

    def shutdown(self) -> None:
        """Arrête proprement le moteur TTS et ferme PowerShell."""
        logger.info("Arrêt TTS...")
        self._stop.set()

        # Ferme PowerShell proprement
        if self._ps and self._ps.poll() is None:
            try:
                self._ps.stdin.write("exit\n")
                self._ps.stdin.flush()
                self._ps.wait(timeout=2)
            except Exception:
                self._ps.kill()

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=4)

        logger.info("TTS arrêté.")


# ══════════════════════════════════════════════════════════════════════ #
#  Test standalone                                                        #
# ══════════════════════════════════════════════════════════════════════ #

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s"
    )

    print("Démarrage du moteur TTS (PowerShell persistant)...")
    print("Veuillez patienter...\n")

    tts = TTSEngine(lang="fr", rate=0, volume=1.0)

    print("Voix disponibles :")
    for v in tts.list_voices():
        print(f"  [{v['index']}] {v['name']}")

    print("\nCommandes :")
    print("  t        — Test des 3 niveaux (info → warning → danger)")
    print("  +        — Plus rapide")
    print("  -        — Plus lent")
    print("  0..9     — Changer de voix par index")
    print("  [texte]  — Lire le texte")
    print("  q        — Quitter\n")

    while True:
        try:
            cmd = input("> ").strip()
        except EOFError:
            break

        if cmd == 'q':
            break
        elif cmd == 't':
            print("Test en cours — vous devez entendre 3 phrases...")
            tts.test_voice()
        elif cmd == '+':
            tts.speed_up()
        elif cmd == '-':
            tts.slow_down()
        elif cmd.isdigit():
            tts.set_voice_by_index(int(cmd))
        elif cmd:
            tts.speak(cmd, "info")

        time.sleep(0.1)

    tts.shutdown()
    print("Au revoir !")
"""
main.py — Point d'entrée de Vision Assistant (version complète).

Modules intégrés :
  - vision.py          : webcam + détection objets YOLOv8
  - narrator.py        : descriptions vocales enrichies
  - ocr.py             : reconnaissance de texte
  - translation.py     : traduction
  - tts.py             : synthèse vocale PowerShell persistant
  - database.py        : préférences SQLite
  - gui.py             : interface Tkinter
  - audio.py           : détection de sons (klaxon, alarme)
  - face_recognition_module.py : reconnaissance faciale enrichie
  - navigation.py      : GPS réel (mobile) + simulé (PC) + guidage vocal
  - voice_commands.py  : contrôle vocal de l'app
  - statistics.py      : historique et suggestions
  - direction_reader.py : lecture de directions et panneaux
  - api_server.py      : serveur API REST pour l'appli mobile Flutter

Raccourcis clavier (fenêtre vidéo) :
  q/Échap  — Quitter          ESPACE — OCR immédiat
  d        — Décrire scène    v      — Test voix
  +/-      — Vitesse TTS      r      — Reset narrateur
  o        — OCR on/off       t      — Traduction on/off
  g        — Guidage on/off   s      — Sauvegarder frame
  f        — Enregistrer visage     F      — Reconnaitre visages on/off
  n        — Statut navigation      e      — URGENCE
  p        — Suggestions            TAB    — Commandes vocales on/off
"""

import cv2
import logging
import time
import json
import os
import argparse
import threading
import signal
import sys
from typing import Optional

# ── Modules locaux ──────────────────────────────────────────────────
from database             import init_db, get_preference, set_preference, \
                                  save_ocr_entry, save_detection_entry
from tts                  import TTSEngine
from ocr                  import OCRReader
from translation          import Translator
from vision               import VisionDetector
from gui                  import AssistantGUI
from audio                import AudioDetector
from face_recognition_module import FaceRecognizer
from navigation           import NavigationModule
from voice_commands       import VoiceCommandListener
from statistics           import StatisticsManager
from direction_reader     import DirectionReader

# ── Logging ─────────────────────────────────────────────────────────
LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s : %(message)s"
logging.basicConfig(
    level=logging.INFO, format=LOG_FORMAT,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("vision_assistant.log", encoding="utf-8"),
    ]
)
logger = logging.getLogger("main")


# ════════════════════════════════════════════════════════════════════ #
#  Chargement config                                                   #
# ════════════════════════════════════════════════════════════════════ #

def load_config(path="config.json") -> dict:
    default = {
        "language":       {"tts_lang":"fr","ocr_lang":"fra+eng",
                           "translation_target":"fr","translation_source":"auto"},
        "tts":            {"rate":0,"volume":1.0,"voice_index":0},
        "detection":      {"model":"yolov8n.pt","confidence_threshold":0.5,
                           "announce_interval":4.0},
        "ocr":            {"enabled":True,"interval":5.0,"save_to_file":False},
        "translation":    {"enabled":True},
        "guidance":       {"enabled":True},
        "camera":         {"device_index":0,"width":640,"height":480,"fps":30},
        "audio":          {"enabled":True,"loud_threshold":0.35,
                           "sudden_threshold":0.25,"cooldown":3.0},
        "face_recognition":{"enabled":False,"confidence_threshold":0.5,
                             "announce_interval":5.0},
        "navigation":     {"enabled":True,"arrival_radius":20.0,
                           "guidance_interval":10.0},
        "voice_commands": {"enabled":True,"language":"fr-FR","use_offline":False},
        "statistics":     {"enabled":True,"suggest_on_startup":True},
        "discrete_mode":  {"enabled":False},
    }
    try:
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        logger.info(f"Configuration chargée depuis '{path}'")
        return cfg
    except FileNotFoundError:
        logger.warning(f"'{path}' introuvable — valeurs par défaut.")
        return default
    except json.JSONDecodeError as e:
        logger.error(f"Erreur JSON '{path}': {e}")
        return default


# ════════════════════════════════════════════════════════════════════ #
#  Application principale                                              #
# ════════════════════════════════════════════════════════════════════ #

class VisionAssistant:

    def __init__(self, config: dict, no_gui: bool = False):
        self.config  = config
        self.no_gui  = no_gui
        self.running = False

        # États
        self.ocr_enabled         = bool(int(get_preference("ocr_enabled",         "1")))
        self.translation_enabled = bool(int(get_preference("translation_enabled", "1")))
        self.guidance_enabled    = bool(int(get_preference("guidance_enabled",    "1")))
        self.face_mode_enabled   = config["face_recognition"]["enabled"]
        self.audio_enabled       = config["audio"]["enabled"]

        # Timers et buffers
        self._last_ocr_time  = 0.0
        self._ocr_interval   = config["ocr"]["interval"]
        self._fps_buffer     = []
        self._fps_window     = 30
        self._last_frame     = None   # Frame courante (pour commandes vocales)

        logger.info("=== Démarrage de Vision Assistant ===")
        self._init_modules()

    # ---------------------------------------------------------------- #
    #  Initialisation                                                    #
    # ---------------------------------------------------------------- #

    def _init_modules(self) -> None:
        cfg_lang = self.config["language"]
        cfg_tts  = self.config["tts"]
        cfg_det  = self.config["detection"]
        cfg_ocr  = self.config["ocr"]
        cfg_cam  = self.config["camera"]
        cfg_aud  = self.config["audio"]
        cfg_face = self.config["face_recognition"]
        cfg_nav  = self.config["navigation"]
        cfg_vc   = self.config["voice_commands"]

        # Surcharge depuis DB
        tts_lang   = get_preference("tts_lang",  cfg_lang["tts_lang"])
        tts_rate   = int(get_preference("tts_rate", str(cfg_tts["rate"])))
        ocr_lang   = get_preference("ocr_lang",  cfg_lang["ocr_lang"])
        tgt_lang   = get_preference("translation_target", cfg_lang["translation_target"])
        src_lang   = get_preference("translation_source", cfg_lang["translation_source"])
        confidence = float(get_preference("confidence_threshold",
                                          str(cfg_det["confidence_threshold"])))
        interval   = float(get_preference("announce_interval",
                                          str(cfg_det["announce_interval"])))

        # 1. TTS
        logger.info("Init TTS...")
        self.tts = TTSEngine(
            lang=tts_lang, rate=tts_rate,
            volume=cfg_tts["volume"], voice_index=cfg_tts["voice_index"]
        )

        # 2. Statistiques
        logger.info("Init Statistiques...")
        self.stats = StatisticsManager()

        # 3. OCR
        logger.info("Init OCR...")
        self.ocr = OCRReader(
            lang=ocr_lang,
            min_confidence=cfg_ocr.get("min_confidence", 60),
            save_to_file=cfg_ocr["save_to_file"],
        )

        # 4. Traducteur
        logger.info("Init Traducteur...")
        self.translator = Translator(source=src_lang, target=tgt_lang)

        # 5. Détecteur vision
        logger.info("Init Détecteur vidéo...")
        self.detector = VisionDetector(
            camera_index=cfg_cam["device_index"],
            width=cfg_cam["width"], height=cfg_cam["height"],
            fps=cfg_cam["fps"], model_name=cfg_det["model"],
            confidence=confidence, announce_interval=interval,
            on_announce=self._on_announce,
            on_detection=self._on_objects_detected,
        )

        # 6. Audio
        logger.info("Init Détection audio...")
        self.audio = AudioDetector(
            on_sound=self._on_sound_detected,
            loud_threshold=cfg_aud["loud_threshold"],
            sudden_threshold=cfg_aud["sudden_threshold"],
            cooldown=cfg_aud["cooldown"],
        )

        # 7. Reconnaissance faciale
        logger.info("Init Reconnaissance faciale...")
        self.face_rec = FaceRecognizer(
            on_recognized=self._on_face_recognized,
            confidence_threshold=cfg_face["confidence_threshold"],
            announce_interval=cfg_face["announce_interval"],
        )

        # 8. Navigation
        logger.info("Init Navigation...")
        self.navigation = NavigationModule(
            on_instruction=self._on_nav_instruction,
            arrival_radius=cfg_nav["arrival_radius"],
            guidance_interval=cfg_nav["guidance_interval"],
        )

        # 9. Commandes vocales
        logger.info("Init Commandes vocales...")
        self.voice_cmd = VoiceCommandListener(
            callbacks=self._build_voice_callbacks(),
            language=cfg_vc["language"],
            use_offline=cfg_vc["use_offline"],
        )

        # 10. Lecture de directions
        logger.info("Init Lecture de directions...")
        self.direction_reader = DirectionReader(
            on_direction=self._on_direction_instruction,
        )

        # 11. GUI
        self.gui: Optional[AssistantGUI] = None
        if not self.no_gui:
            logger.info("Init GUI...")
            self.gui = AssistantGUI(
                on_toggle_ocr=self._gui_toggle_ocr,
                on_toggle_translation=self._gui_toggle_translation,
                on_toggle_guidance=self._gui_toggle_guidance,
                on_change_lang=self._gui_change_lang,
                on_change_rate=self._gui_change_rate,
                on_quit=self.stop,
            )

    # ---------------------------------------------------------------- #
    #  Callbacks vocaux                                                  #
    # ---------------------------------------------------------------- #

    def _build_voice_callbacks(self) -> dict:
        """Construit le dictionnaire des callbacks pour VoiceCommandListener."""
        return {
            "ocr_now":            self._cmd_ocr_now,
            "describe_scene":     self._cmd_describe_scene,
            "toggle_translation": self._cmd_toggle_translation,
            "toggle_guidance":    self._cmd_toggle_guidance,
            "toggle_ocr":         self._cmd_toggle_ocr,
            "emergency":          self._cmd_emergency,
            "navigate_to":        self._cmd_navigate_to,
            "save_position":      self._cmd_save_position,
            "speed_up":           lambda: self.tts.speed_up(),
            "slow_down":          lambda: self.tts.slow_down(),
            "status":             self._cmd_status,
            "list_places":        self._cmd_list_places,
            "recognize_face":     self._cmd_recognize_face,
            "register_face":      self._cmd_register_face,
            "quit":               self.stop,
        }

    # ── Implémentations des commandes vocales ──────────────────────

    def _cmd_ocr_now(self) -> None:
        self._last_ocr_time = 0
        self.tts.speak("Lecture du texte en cours.", "system")

    def _cmd_describe_scene(self) -> None:
        if self._last_frame is not None:
            desc = self.detector.describe_scene_now(self._last_frame)
            self.tts.speak_scene(desc)
            if self.gui: self.gui.log(f"[SCÈNE] {desc}", "INFO")

    def _cmd_toggle_translation(self) -> None:
        self.translation_enabled = not self.translation_enabled
        state = "activée" if self.translation_enabled else "désactivée"
        self.tts.speak(f"Traduction {state}.", "system")

    def _cmd_toggle_guidance(self) -> None:
        self.guidance_enabled = not self.guidance_enabled
        state = "activé" if self.guidance_enabled else "désactivé"
        self.tts.speak(f"Guidage {state}.", "system")

    def _cmd_toggle_ocr(self) -> None:
        self.ocr_enabled = not self.ocr_enabled
        state = "activé" if self.ocr_enabled else "désactivé"
        self.tts.speak(f"OCR {state}.", "system")

    def _cmd_emergency(self) -> None:
        alert = self.navigation.emergency_alert()
        self.tts.speak_now(alert, "danger")
        if self.gui: self.gui.log(f"[URGENCE] {alert}", "ERROR")

    def _cmd_navigate_to(self, destination: str = "") -> None:
        if destination:
            self.navigation.set_destination_by_name(destination)
        else:
            self.tts.speak("Veuillez préciser la destination.", "system")

    def _cmd_save_position(self) -> None:
        msg = self.navigation.save_current_as("Position actuelle")
        self.tts.speak(msg, "system")

    def _cmd_status(self) -> None:
        nav_status = self.navigation.get_status()
        summary = (f"Guidage : {'actif' if self.guidance_enabled else 'inactif'}. "
                   f"OCR : {'actif' if self.ocr_enabled else 'inactif'}. "
                   f"Traduction : {'active' if self.translation_enabled else 'inactive'}. "
                   f"{nav_status}")
        self.tts.speak(summary, "system")

    def _cmd_list_places(self) -> None:
        places = self.navigation.list_places()
        msg = "Lieux disponibles : " + ", ".join(places[:8]) + "."
        self.tts.speak(msg, "system")

    def _cmd_recognize_face(self) -> None:
        count = self.face_rec.known_count
        if count == 0:
            self.tts.speak("Aucun visage enregistré. Appuyez sur F pour en enregistrer un.", "system")
        else:
            self.tts.speak(f"{count} visage(s) connu(s). Activation de la reconnaissance.", "system")
            self.face_mode_enabled = True

    def _cmd_register_face(self, name: str = "") -> None:
        if not name:
            self.tts.speak("Veuillez préciser le nom de la personne.", "system")
            return
        if self._last_frame is not None:
            ok = self.face_rec.register_face(self._last_frame, name)
            if ok:
                self.tts.speak(f"Visage de {name} enregistré.", "system")
            else:
                self.tts.speak("Échec de l'enregistrement. Assurez-vous qu'un visage est visible.", "system")

    # ---------------------------------------------------------------- #
    #  Callbacks modules                                                 #
    # ---------------------------------------------------------------- #

    def _on_announce(self, text: str, priority: str) -> None:
        """Appelé par le narrateur pour les annonces vocales."""
        if not self.guidance_enabled:
            return
        logger.info(f"[{priority.upper()}] {text}")
        tag = {"danger":"ERROR","warning":"DETECTION","info":"DETECTION"}.get(priority,"INFO")
        if self.gui:
            self.gui.log(f"[{priority.upper()}] {text}", tag)
        if priority == "danger":
            self.tts.speak_now(text, "danger")
        elif priority == "warning":
            self.tts.speak(text, "warning")
        else:
            self.tts.speak(text, "info")

    def _on_objects_detected(self, detections: list) -> None:
        """Mise à jour GUI + stats lors de chaque détection."""
        if self.gui:
            self.gui.update_objects([d["label_fr"] for d in detections[:3]])
        # Stats : on log uniquement les objets principaux (pas chaque frame)
        if detections:
            self.stats.log_detection(detections[0]["label_fr"],
                                     detections[0].get("zone",""))

    def _on_sound_detected(self, event_type: str, message: str) -> None:
        """Appelé lors d'un son dangereux détecté."""
        logger.info(f"[AUDIO] {message}")
        self.tts.speak_now(message, "danger")
        self.stats.log_audio_event(event_type)
        if self.gui:
            self.gui.log(f"[SON] {message}", "ERROR")

    def _on_face_recognized(self, name: str, confidence: float) -> None:
        """Appelé lors de la reconnaissance d'un visage."""
        if name == "Inconnu":
            msg = "Personne inconnue détectée."
        else:
            msg = f"Bonjour {name} !"
        logger.info(f"[VISAGE] {msg} (conf: {confidence:.0%})")
        self.tts.speak(msg, "info")
        if self.gui:
            self.gui.log(f"[VISAGE] {msg}", "TTS")

    def _on_nav_instruction(self, text: str) -> None:
        """Appelé par le module de navigation."""
        logger.info(f"[NAV] {text}")
        self.tts.speak(text, "system")
        if self.gui:
            self.gui.log(f"[NAV] {text}", "INFO")

    def _on_direction_instruction(self, text: str, priority: str) -> None:
        """Appelé par le module de lecture de directions."""
        logger.info(f"[DIR/{priority.upper()}] {text}")
        if priority == "danger":
            self.tts.speak_now(text, "danger")
        elif priority == "warning":
            self.tts.speak(text, "warning")
        else:
            self.tts.speak(text, "info")
        if self.gui:
            tag = {"danger": "ERROR", "warning": "DETECTION", "info": "INFO"}.get(priority, "INFO")
            self.gui.log(f"[DIR] {text}", tag)

    # ---------------------------------------------------------------- #
    #  Callbacks GUI                                                     #
    # ---------------------------------------------------------------- #

    def _gui_toggle_ocr(self, state: bool) -> None:
        self.ocr_enabled = state
        set_preference("ocr_enabled", str(int(state)))

    def _gui_toggle_translation(self, state: bool) -> None:
        self.translation_enabled = state
        set_preference("translation_enabled", str(int(state)))

    def _gui_toggle_guidance(self, state: bool) -> None:
        self.guidance_enabled = state
        set_preference("guidance_enabled", str(int(state)))

    def _gui_change_lang(self, lang: str) -> None:
        set_preference("tts_lang", lang)
        self.tts.speak(f"Langue changée.", "system")

    def _gui_change_rate(self, rate: int) -> None:
        self.tts.set_rate(rate)
        set_preference("tts_rate", str(rate))

    # ---------------------------------------------------------------- #
    #  Traitement OCR                                                    #
    # ---------------------------------------------------------------- #

    def _process_ocr(self, frame) -> None:
        now = time.time()
        if now - self._last_ocr_time < self._ocr_interval:
            return
        self._last_ocr_time = now
        if not self.ocr_enabled or not self.ocr.is_available:
            return

        text, confidence = self.ocr.extract_text(frame)
        if not text or confidence < 30:
            return
        if not self.ocr.has_text_changed(text):
            return

        logger.info(f"[OCR] '{text[:80]}' (conf: {confidence:.0f}%)")
        if self.gui:
            self.gui.update_ocr_text(text)
            self.gui.log(f"OCR: {text[:80]}", "OCR")

        translated = text
        if self.translation_enabled and self.translator.is_available:
            translated = self.translator.translate(text)
            if translated and translated != text:
                logger.info(f"[TRADUCTION] '{translated[:80]}'")
                if self.gui:
                    self.gui.log(f"Traduction: {translated[:80]}", "TRANSLATE")

        save_ocr_entry(text, translated,
                       self.config["language"]["translation_source"],
                       self.config["language"]["translation_target"])
        self.stats.log_ocr(text,
                           lang=self.config["language"]["translation_source"],
                           translated=(translated != text))

        self.tts.speak(f"Texte détecté : {translated}", "info")

    # ---------------------------------------------------------------- #
    #  Gestion clavier                                                   #
    # ---------------------------------------------------------------- #

    def _handle_key(self, key: int, frame) -> bool:
        if key in (ord('q'), 27):
            return True

        elif key == ord('d'):
            desc = self.detector.describe_scene_now(frame)
            self.tts.speak_scene(desc)
            if self.gui: self.gui.log(f"[SCÈNE] {desc}", "INFO")

        elif key == ord('v'):
            self.tts.test_voice()

        elif key == ord('+') or key == 43:
            self.tts.speed_up()
            set_preference("tts_rate", str(self.tts.rate))

        elif key == ord('-') or key == 45:
            self.tts.slow_down()
            set_preference("tts_rate", str(self.tts.rate))

        elif key == ord('r'):
            self.detector.reset_narrator()
            self.tts.speak("Narrateur réinitialisé.", "system")

        elif key == ord('o'):
            self.ocr_enabled = not self.ocr_enabled
            state = "activé" if self.ocr_enabled else "désactivé"
            self.tts.speak(f"OCR {state}.", "system")
            set_preference("ocr_enabled", str(int(self.ocr_enabled)))

        elif key == ord('t'):
            self.translation_enabled = not self.translation_enabled
            state = "activée" if self.translation_enabled else "désactivée"
            self.tts.speak(f"Traduction {state}.", "system")
            set_preference("translation_enabled", str(int(self.translation_enabled)))

        elif key == ord('g'):
            self.guidance_enabled = not self.guidance_enabled
            state = "activé" if self.guidance_enabled else "désactivé"
            self.tts.speak(f"Guidage {state}.", "system")
            set_preference("guidance_enabled", str(int(self.guidance_enabled)))

        elif key == ord(' '):
            self._last_ocr_time = 0
            self.tts.speak("Lecture du texte en cours.", "system")

        elif key == ord('s'):
            filename = f"capture_{int(time.time())}.jpg"
            cv2.imwrite(filename, frame)
            self.tts.speak("Image sauvegardée.", "system")

        elif key == ord('f'):
            # Enregistre le visage visible sous un nom par défaut
            name = f"Personne_{int(time.time())}"
            ok   = self.face_rec.register_face(frame, name)
            msg  = f"Visage enregistré sous {name}." if ok else "Aucun visage détecté."
            self.tts.speak(msg, "system")
            if self.gui: self.gui.log(msg, "INFO")

        elif key == ord('F'):
            self.face_mode_enabled = not self.face_mode_enabled
            state = "activée" if self.face_mode_enabled else "désactivée"
            self.tts.speak(f"Reconnaissance faciale {state}.", "system")

        elif key == ord('n'):
            self.tts.speak(self.navigation.get_status(), "system")

        elif key == ord('e'):
            self._cmd_emergency()

        elif key == ord('p'):
            suggestions = self.stats.get_suggestions()
            if suggestions:
                self.tts.speak(suggestions[0], "system")
                if self.gui: self.gui.log(f"Suggestion: {suggestions[0]}", "INFO")
            else:
                self.tts.speak("Aucune suggestion pour l'instant.", "system")

        elif key == 9:   # TAB
            if self.voice_cmd.is_running:
                self.voice_cmd.stop()
                self.tts.speak("Commandes vocales désactivées.", "system")
            else:
                ok = self.voice_cmd.start()
                if ok:
                    self.tts.speak("Commandes vocales activées. Parlez maintenant.", "system")
                else:
                    self.tts.speak("Microphone indisponible.", "system")

        return False

    # ---------------------------------------------------------------- #
    #  Boucle vidéo                                                      #
    # ---------------------------------------------------------------- #

    def _video_loop(self) -> None:
        prev_time      = time.time()
        nav_timer      = time.time()

        try:
            while self.running:
                ret, frame = self.detector.read_frame()
                if not ret or frame is None:
                    time.sleep(0.1)
                    continue

                self._last_frame = frame

                # FPS
                now      = time.time()
                elapsed  = now - prev_time
                prev_time = now
                fps      = 1.0 / elapsed if elapsed > 0 else 0
                self._fps_buffer.append(fps)
                if len(self._fps_buffer) > self._fps_window:
                    self._fps_buffer.pop(0)
                avg_fps = sum(self._fps_buffer) / len(self._fps_buffer)
                if self.gui and self.detector.frame_count % 15 == 0:
                    self.gui.update_fps(avg_fps)

                # Détection objets
                detections = []
                if self.guidance_enabled and self.detector.is_model_loaded:
                    detections = self.detector.detect(frame)

                # OCR
                if self.ocr_enabled:
                    self._process_ocr(frame)

                # Reconnaissance faciale (toutes les 10 frames)
                if self.face_mode_enabled and self.detector.frame_count % 10 == 0:
                    face_results = self.face_rec.process(frame)
                    if face_results:
                        frame = self.face_rec.draw_faces(frame, face_results)

                # Lecture de directions (toutes les 15 frames)
                if self.guidance_enabled and detections and self.detector.frame_count % 15 == 0:
                    ocr_text = ""
                    if hasattr(self.ocr, '_last_text'):
                        ocr_text = self.ocr._last_text or ""
                    self.direction_reader.process(
                        detections, ocr_text=ocr_text,
                        frame_w=frame.shape[1], frame_h=frame.shape[0]
                    )

                # Navigation (mise à jour périodique)
                if (now - nav_timer) >= 5.0:
                    nav_timer = now
                    self.navigation.update()

                # Annotations visuelles
                display = frame.copy()
                if detections:
                    display = self.detector.draw_detections(display, detections)
                if self.ocr_enabled:
                    display = self.ocr.draw_text_boxes(display)
                display = self.detector.draw_overlay(
                    display, fps=avg_fps,
                    ocr_active=self.ocr_enabled,
                    tts_busy=self.tts.is_busy,
                )

                # Indicateurs supplémentaires
                self._draw_extra_indicators(display)

                cv2.imshow("Vision Assistant — q pour quitter", display)

                key = cv2.waitKey(1) & 0xFF
                if key != 255:
                    if self._handle_key(key, frame):
                        self.running = False
                        break

        except Exception as e:
            logger.error(f"Erreur boucle vidéo : {e}")
        finally:
            self.detector.release()
            if self.gui:
                try: self.gui.root.after(0, self.gui.root.quit)
                except: pass

    def _draw_extra_indicators(self, frame) -> None:
        """Ajoute des indicateurs d'état des modules supplémentaires."""
        h, w = frame.shape[:2]
        y    = h - 48 - 18
        indicators = []
        if self.audio.is_running:
            lvl = self.audio.get_current_level()
            color = (0,0,255) if lvl > 0.3 else (0,200,0)
            indicators.append((f"MIC:{lvl:.2f}", color))
        if self.face_mode_enabled:
            indicators.append(("FACE", (200,150,0)))
        if self.navigation.is_navigating:
            indicators.append(("NAV", (0,200,255)))
        if self.voice_cmd.is_running:
            indicators.append(("VOX", (150,0,200)))

        x = 6
        for text, color in indicators:
            cv2.putText(frame, text, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
            x += 70

    # ---------------------------------------------------------------- #
    #  Run / Stop                                                        #
    # ---------------------------------------------------------------- #

    def run(self) -> None:
        if not self.detector.open_camera():
            logger.error("Caméra inaccessible.")
            self.tts.speak("Erreur : caméra non disponible.", "danger")
            return

        self.running = True

        # Démarrage des modules asynchrones
        if self.audio_enabled:
            self.audio.start()

        if self.config["voice_commands"]["enabled"]:
            self.voice_cmd.start()

        # Suggestions au démarrage
        if self.config["statistics"]["suggest_on_startup"]:
            suggestions = self.stats.get_suggestions()
            if suggestions:
                threading.Timer(5.0, lambda: self.tts.speak(suggestions[0], "system")).start()

        self.tts.speak(
            "Vision Assistant démarré. Je surveille votre environnement.", "info"
        )
        logger.info("Boucle principale démarrée.")

        if self.gui:
            self.gui.set_status("En cours", "#a6e3a1")

        # Boucle vidéo dans un thread secondaire
        video_thread = threading.Thread(
            target=self._video_loop, name="Video-Loop", daemon=True
        )
        video_thread.start()

        # GUI sur le thread principal (obligatoire Windows)
        try:
            if self.gui:
                self.gui.root.mainloop()
            else:
                video_thread.join()
        except KeyboardInterrupt:
            logger.info("Interruption clavier.")
        finally:
            self.stop()

    def stop(self) -> None:
        if not self.running:
            return
        logger.info("Arrêt de Vision Assistant...")
        self.running = False

        self.audio.stop()
        self.voice_cmd.stop()
        self.stats.end_session()

        self.tts.speak_now("Vision Assistant arrêté. À bientôt.", "system")
        time.sleep(2)
        self.tts.shutdown()

        if self.gui:
            self.gui.close()

        logger.info("=== Vision Assistant arrêté ===")


# ════════════════════════════════════════════════════════════════════ #
#  CLI                                                                 #
# ════════════════════════════════════════════════════════════════════ #

def parse_args():
    p = argparse.ArgumentParser(description="Vision Assistant")
    p.add_argument("--no-gui",      action="store_true")
    p.add_argument("--camera",      type=int, default=None)
    p.add_argument("--lang",        type=str, default=None)
    p.add_argument("--config",      type=str, default="config.json")
    p.add_argument("--list-voices", action="store_true")
    p.add_argument("--reset-prefs", action="store_true")
    p.add_argument("--stats",       action="store_true", help="Affiche les statistiques")
    p.add_argument("--navigate-to", type=str, default=None, help="Démarrer navigation vers un lieu")
    p.add_argument("--api",         action="store_true", help="Démarrer le serveur API (mode mobile)")
    p.add_argument("--api-port",    type=int, default=8000, help="Port du serveur API")
    return p.parse_args()


def main():
    args   = parse_args()
    config = load_config(args.config)
    init_db()

    if args.reset_prefs:
        from database import reset_preferences
        reset_preferences()
        print("Préférences réinitialisées.")
        return

    if args.camera is not None:
        config["camera"]["device_index"] = args.camera
    if args.lang:
        config["language"]["tts_lang"] = args.lang
        set_preference("tts_lang", args.lang)

    if args.list_voices:
        tts = TTSEngine()
        print("\nVoix TTS disponibles :")
        for v in tts.list_voices():
            print(f"  [{v['index']}] {v['name']}")
        tts.shutdown()
        return

    if args.stats:
        stats = StatisticsManager()
        print(stats.vocal_summary())
        return

    if args.api:
        # Mode serveur API pour l'application mobile
        import uvicorn
        config["api_server"] = {"host": "0.0.0.0", "port": args.api_port}
        print(f"\n{'='*62}")
        print(f"  Vision Assistant -- Mode API Mobile")
        print(f"  Serveur sur http://0.0.0.0:{args.api_port}")
        print(f"  Documentation : http://0.0.0.0:{args.api_port}/docs")
        print(f"{'='*62}\n")
        uvicorn.run("api_server:app", host="0.0.0.0", port=args.api_port,
                    log_level="info", reload=False)
        return

    print("\n" + "="*62)
    print("  (O) Vision Assistant -- Aide aux malvoyants")
    print("="*62)
    print("  Raccourcis clavier :")
    print("    q/Echap  Quitter         ESPACE  OCR immediat")
    print("    d        Decrire scene   v       Test voix")
    print("    +/-      Vitesse TTS     r       Reset narrateur")
    print("    o        OCR on/off      t       Traduction on/off")
    print("    g        Guidage on/off  s       Sauvegarder frame")
    print("    f        Enregistrer visage      F  Faces on/off")
    print("    n        Statut navigation       e  URGENCE")
    print("    p        Suggestions             TAB Commandes vocales")
    print("="*62)
    print("  Commandes vocales (TAB pour activer) :")
    print("    'Lire texte' | 'Decrire scene' | 'Aller a Pharmacie'")
    print("    'Urgence' | 'Plus rapide' | 'Statut' | 'Arreter'")
    print("="*62 + "\n")

    app = VisionAssistant(config=config, no_gui=args.no_gui)

    if args.navigate_to:
        threading.Timer(3.0, lambda: app.navigation.set_destination_by_name(args.navigate_to)).start()

    def sig_handler(sig, frame):
        if app: app.stop()
        sys.exit(0)
    signal.signal(signal.SIGINT,  sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    app.run()


if __name__ == "__main__":
    main()

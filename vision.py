"""
vision.py — Capture webcam et détection d'objets avec YOLOv8.

Ce module gère :
  - L'accès au flux vidéo via OpenCV.
  - La détection d'objets en temps réel via Ultralytics YOLOv8.
  - L'annotation visuelle enrichie (boîtes colorées, jauge de distance,
    indicateur de mouvement, grille de zones 3×3).
  - Le déclenchement des descriptions vocales via ObjectNarrator.
"""

import cv2
import numpy as np
import logging
import time
from typing import List, Dict, Optional, Tuple, Callable

from narrator import ObjectNarrator

logger = logging.getLogger(__name__)

# ── Traduction FR des 80 classes COCO ─────────────────────────────────
LABELS_FR = {
    "person":         "personne",       "bicycle":        "vélo",
    "car":            "voiture",        "motorcycle":     "moto",
    "airplane":       "avion",          "bus":            "bus",
    "train":          "train",          "truck":          "camion",
    "boat":           "bateau",         "traffic light":  "feu de circulation",
    "fire hydrant":   "borne incendie", "stop sign":      "panneau stop",
    "parking meter":  "parcmètre",      "bench":          "banc",
    "bird":           "oiseau",         "cat":            "chat",
    "dog":            "chien",          "horse":          "cheval",
    "sheep":          "mouton",         "cow":            "vache",
    "elephant":       "éléphant",       "bear":           "ours",
    "zebra":          "zèbre",          "giraffe":        "girafe",
    "backpack":       "sac à dos",      "umbrella":       "parapluie",
    "handbag":        "sac à main",     "tie":            "cravate",
    "suitcase":       "valise",         "frisbee":        "frisbee",
    "skis":           "skis",           "snowboard":      "snowboard",
    "sports ball":    "ballon",         "kite":           "cerf-volant",
    "baseball bat":   "batte",          "baseball glove": "gant de baseball",
    "skateboard":     "skateboard",     "surfboard":      "planche de surf",
    "tennis racket":  "raquette",       "bottle":         "bouteille",
    "wine glass":     "verre à vin",    "cup":            "tasse",
    "fork":           "fourchette",     "knife":          "couteau",
    "spoon":          "cuillère",       "bowl":           "bol",
    "banana":         "banane",         "apple":          "pomme",
    "sandwich":       "sandwich",       "orange":         "orange",
    "broccoli":       "brocoli",        "carrot":         "carotte",
    "hot dog":        "hot-dog",        "pizza":          "pizza",
    "donut":          "beignet",        "cake":           "gâteau",
    "chair":          "chaise",         "couch":          "canapé",
    "potted plant":   "plante",         "bed":            "lit",
    "dining table":   "table",          "toilet":         "toilettes",
    "tv":             "télévision",     "laptop":         "ordinateur portable",
    "mouse":          "souris",         "remote":         "télécommande",
    "keyboard":       "clavier",        "cell phone":     "téléphone",
    "microwave":      "micro-ondes",    "oven":           "four",
    "toaster":        "grille-pain",    "sink":           "évier",
    "refrigerator":   "réfrigérateur",  "book":           "livre",
    "clock":          "horloge",        "vase":           "vase",
    "scissors":       "ciseaux",        "teddy bear":     "nounours",
    "hair drier":     "sèche-cheveux",  "toothbrush":     "brosse à dents",
}

# ── Couleurs BGR par catégorie sémantique ─────────────────────────────
CATEGORY_COLORS = {
    "danger":    (0,   0,   255),   # Rouge vif
    "person":    (0,   165, 255),   # Orange
    "vehicle":   (30,  80,  255),   # Rouge-bleu
    "animal":    (255, 160, 0  ),   # Bleu clair
    "furniture": (0,   200, 60 ),   # Vert
    "food":      (200, 0,   200),   # Magenta
    "default":   (0,   220, 220),   # Jaune
}

_VEHICLES  = {"voiture","camion","bus","moto","vélo","train","avion","bateau"}
_ANIMALS   = {"chien","chat","cheval","oiseau","vache","mouton","ours","éléphant"}
_FURNITURE = {"chaise","canapé","lit","table","banc"}
_FOOD      = {"bouteille","tasse","pomme","banane","pizza","sandwich","gâteau","biscuit"}
_DANGER    = {"voiture","camion","bus","moto","cheval","feu de circulation"}


class VisionDetector:
    """
    Détecteur d'objets en temps réel avec descriptions vocales enrichies.
    """

    def __init__(self,
                 camera_index:      int   = 0,
                 width:             int   = 640,
                 height:            int   = 480,
                 fps:               int   = 30,
                 model_name:        str   = "yolov8n.pt",
                 confidence:        float = 0.5,
                 announce_interval: float = 3.0,
                 on_announce:       Optional[Callable] = None,
                 on_detection:      Optional[Callable] = None):
        """
        Args:
            on_announce:  Callback(text: str, priority: str) pour les annonces vocales.
            on_detection: Callback(detections: list) pour accès aux données brutes.
        """
        self.camera_index = camera_index
        self.width        = width
        self.height       = height
        self.fps          = fps
        self.model_name   = model_name
        self.confidence   = confidence
        self.on_announce  = on_announce
        self.on_detection = on_detection

        self._cap          = None
        self._model        = None
        self._frame_count  = 0
        self._last_detections: List[Dict] = []

        # Narrateur vocal
        self._narrator = ObjectNarrator(
            announce_interval = announce_interval,
            danger_interval   = 1.2,
            max_objects_desc  = 4,
        )

        self._load_model()

    # ------------------------------------------------------------------ #
    #  Chargement du modèle                                                 #
    # ------------------------------------------------------------------ #

    def _load_model(self) -> None:
        try:
            from ultralytics import YOLO
            logger.info(f"Chargement du modèle {self.model_name}...")
            self._model = YOLO(self.model_name)
            logger.info("Modèle YOLO chargé avec succès.")
        except ImportError:
            logger.error("ultralytics non installé : pip install ultralytics")
        except Exception as e:
            logger.error(f"Erreur chargement YOLO : {e}")

    # ------------------------------------------------------------------ #
    #  Gestion caméra                                                        #
    # ------------------------------------------------------------------ #

    def open_camera(self) -> bool:
        try:
            self._cap = cv2.VideoCapture(self.camera_index)
            if not self._cap.isOpened():
                return False
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS,          self.fps)
            w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            logger.info(f"Caméra ouverte : {w}×{h}")
            return True
        except Exception as e:
            logger.error(f"Erreur ouverture caméra : {e}")
            return False

    def read_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._cap or not self._cap.isOpened():
            return False, None
        ret, frame = self._cap.read()
        if ret:
            self._frame_count += 1
        return ret, frame

    def release(self) -> None:
        if self._cap:
            self._cap.release()
        cv2.destroyAllWindows()
        logger.info("Caméra libérée.")

    # ------------------------------------------------------------------ #
    #  Détection + narration                                                #
    # ------------------------------------------------------------------ #

    def detect(self, frame: np.ndarray) -> List[Dict]:
        """
        Détecte les objets et déclenche les annonces vocales.

        Retourne la liste des détections enrichies avec :
        label_en, label_fr, confidence, bbox, zone, area_ratio.
        """
        if not self._model:
            return []

        h, w = frame.shape[:2]

        try:
            results = self._model(frame, conf=self.confidence, verbose=False)
            detections = []

            for result in results:
                if result.boxes is None:
                    continue
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf      = float(box.conf[0])
                    cls_id    = int(box.cls[0])
                    label_en  = result.names.get(cls_id, "unknown")
                    label_fr  = LABELS_FR.get(label_en, label_en)
                    cx        = (x1 + x2) // 2
                    col       = min(int(cx / w * 3), 2)
                    zone      = ["gauche", "centre", "droite"][col]
                    area_ratio= ((x2-x1) * (y2-y1)) / (w * h)

                    detections.append({
                        "label_en":   label_en,
                        "label_fr":   label_fr,
                        "confidence": conf,
                        "bbox":       (x1, y1, x2, y2),
                        "zone":       zone,
                        "area_ratio": area_ratio,
                    })

            detections.sort(key=lambda d: d["area_ratio"], reverse=True)
            self._last_detections = detections

            # Callback données brutes
            if detections and self.on_detection:
                self.on_detection(detections)

            # Narrateur → annonce vocale
            if detections and self.on_announce:
                narration = self._narrator.process(detections, w, h)
                if narration:
                    self.on_announce(narration["text"], narration["priority"])

            return detections

        except Exception as e:
            logger.error(f"Erreur détection : {e}")
            return []

    def describe_scene_now(self, frame: np.ndarray) -> str:
        """
        Génère une description complète immédiate de la scène.
        Réinitialise le narrateur pour autoriser une prochaine annonce rapide.
        """
        if not self._last_detections:
            return "Je ne vois rien de particulier pour l'instant."
        h, w = frame.shape[:2]
        text = self._narrator.describe_scene(self._last_detections, w, h)
        self._narrator.reset()
        return text

    def reset_narrator(self) -> None:
        """Réinitialise l'historique du narrateur."""
        self._narrator.reset()

    # ------------------------------------------------------------------ #
    #  Annotation visuelle                                                  #
    # ------------------------------------------------------------------ #

    def draw_detections(self, frame: np.ndarray,
                        detections: List[Dict]) -> np.ndarray:
        """
        Dessine les boîtes, étiquettes, jauge de distance et flèches de mouvement.
        """
        output = frame.copy()
        h, w   = output.shape[:2]

        # ── Grille 3×3 légère ─────────────────────────────────────────
        for col in range(1, 3):
            cv2.line(output, (col * w // 3, 0), (col * w // 3, h), (45, 45, 45), 1)
        for row in range(1, 3):
            cv2.line(output, (0, row * h // 3), (w, row * h // 3), (45, 45, 45), 1)

        # Labels de zones discrets
        zone_labels_pos = [
            ("G",  8,           h//2), ("C",  w//2 - 5, h//2),
            ("D",  2*w//3 + 8,  h//2),
        ]
        for label, x, y in zone_labels_pos:
            cv2.putText(output, label, (x, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (60, 60, 60), 1)

        # ── Objets ────────────────────────────────────────────────────
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label_fr = det["label_fr"]
            conf     = det["confidence"]
            area     = det["area_ratio"]
            movement = det.get("movement", "new")

            color     = self._get_color(det["label_en"], label_fr, area)
            thickness = max(1, min(4, int(area * 18)))

            # Boîte
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

            # Étiquette
            dist_label = self._dist_label(area)
            move_icon  = {"approaching": " ↓", "receding": " ↑",
                          "static": "",        "new": ""}
            tag = f"{label_fr} {conf:.0%} [{dist_label}]{move_icon.get(movement,'')}"

            scale = 0.42
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            ty = max(y1 - 4, th + 6)
            cv2.rectangle(output, (x1, ty - th - 5), (x1 + tw + 6, ty), color, -1)
            cv2.putText(output, tag, (x1 + 3, ty - 3),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)

            # Jauge de proximité (barre latérale droite)
            self._draw_proximity_bar(output, x2 + 3, y1, y2, area, color)

            # Flèche de mouvement sur le centre de la boîte
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            if movement == "approaching":
                self._draw_triangle(output, cx, cy, "down", color)
            elif movement == "receding":
                self._draw_triangle(output, cx, cy, "up",   color)

        return output

    def _draw_proximity_bar(self, frame, x, y1, y2, area, color):
        """Barre verticale indiquant la proximité (vert → rouge)."""
        bh     = y2 - y1
        filled = min(int(area * bh * 5), bh)
        cv2.rectangle(frame, (x, y1), (x + 5, y2), (35, 35, 35), -1)
        if filled > 0:
            r = min(255, int(area * 1200))
            g = max(0,   255 - int(area * 1200))
            cv2.rectangle(frame, (x, y2 - filled), (x + 5, y2), (0, g, r), -1)
        cv2.rectangle(frame, (x, y1), (x + 5, y2), (80, 80, 80), 1)

    def _draw_triangle(self, frame, cx, cy, direction, color):
        """Petit triangle de direction de mouvement."""
        if direction == "down":
            pts = np.array([[cx-7,cy-9],[cx+7,cy-9],[cx,cy+9]])
        else:
            pts = np.array([[cx-7,cy+9],[cx+7,cy+9],[cx,cy-9]])
        cv2.fillPoly(frame, [pts], color)

    def draw_overlay(self, frame: np.ndarray,
                     fps: float = 0,
                     ocr_active: bool = False,
                     tts_busy: bool = False) -> np.ndarray:
        """HUD en bas de l'image."""
        output = frame.copy()
        h, w   = output.shape[:2]

        # Fond
        overlay = output.copy()
        cv2.rectangle(overlay, (0, h - 48), (w, h), (12, 12, 12), -1)
        cv2.addWeighted(overlay, 0.75, output, 0.25, 0, output)

        fps_color = (0,255,0) if fps>=20 else (0,165,255) if fps>=10 else (0,0,255)
        cv2.putText(output, f"FPS:{fps:.0f}", (6, h-28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, fps_color, 1)

        n = len(self._last_detections)
        cv2.putText(output, f"Obj:{n}", (70, h-28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,220,220), 1)

        ocr_c = (0,255,200) if ocr_active else (70,70,70)
        cv2.putText(output, "OCR", (w//2-18, h-28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, ocr_c, 1)

        tts_c = (0,165,255) if tts_busy else (70,70,70)
        cv2.putText(output, "TTS", (w-50, h-28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, tts_c, 1)

        # Légende
        cv2.putText(output,
                    "↓=approche  ↑=recul  [TRES PROCHE/proche/a portee/loin]",
                    (6, h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (100, 100, 100), 1)

        return output

    # Rétrocompatibilité avec main.py (ancien callback on_detection)
    @staticmethod
    def build_announcement(detections: List[Dict], max_objects: int = 3) -> str:
        """Conservé pour rétrocompatibilité. Préférer le callback on_announce."""
        if not detections:
            return ""
        labels = [d["label_fr"] for d in detections[:max_objects]]
        return "Détecté : " + ", ".join(labels) + "."

    # ------------------------------------------------------------------ #
    #  Helpers                                                              #
    # ------------------------------------------------------------------ #

    def _get_color(self, label_en, label_fr, area):
        if label_fr in _DANGER and area > 0.12:
            return CATEGORY_COLORS["danger"]
        if label_en == "person":
            return CATEGORY_COLORS["person"]
        if label_fr in _VEHICLES:
            return CATEGORY_COLORS["vehicle"]
        if label_fr in _ANIMALS:
            return CATEGORY_COLORS["animal"]
        if label_fr in _FURNITURE:
            return CATEGORY_COLORS["furniture"]
        if label_fr in _FOOD:
            return CATEGORY_COLORS["food"]
        return CATEGORY_COLORS["default"]

    def _dist_label(self, area: float) -> str:
        if area > 0.20: return "TRES PROCHE"
        if area > 0.08: return "proche"
        if area > 0.03: return "à portée"
        return "loin"

    @property
    def is_camera_open(self):
        return self._cap is not None and self._cap.isOpened()

    @property
    def is_model_loaded(self):
        return self._model is not None

    @property
    def frame_count(self):
        return self._frame_count

    @property
    def last_detections(self):
        return self._last_detections

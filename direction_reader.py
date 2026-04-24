"""
direction_reader.py — Lecture de directions et orientation spatiale pour malvoyants.

Fonctionnalités :
  - Détection de panneaux de signalisation via YOLO (stop, feu, etc.)
  - Croisement avec OCR pour lire le texte des panneaux
  - Analyse spatiale de l'environnement urbain (trottoir, passage piéton, etc.)
  - Estimation de direction basée sur la caméra
  - Annonces vocales contextuelles pour aider à la navigation

Intégré dans la boucle principale de Vision Assistant.
"""

import cv2
import numpy as np
import logging
import time
from typing import List, Dict, Optional, Tuple
from collections import deque

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════ #
#  Catégories d'objets liés à la navigation                           #
# ═══════════════════════════════════════════════════════════════════ #

# Panneaux et éléments de signalisation (labels YOLO COCO)
SIGN_OBJECTS = {
    "feu de circulation", "panneau stop",
    "borne incendie", "parcmètre",
}

# Éléments de traversée et navigation urbaine
CROSSING_OBJECTS = {
    "feu de circulation",
}

# Véhicules en mouvement (danger pour traversée)
TRAFFIC_OBJECTS = {
    "voiture", "camion", "bus", "moto", "vélo", "train",
}

# Obstacles sur le chemin
PATH_OBSTACLES = {
    "chaise", "table", "banc", "valise", "poubelle",
    "borne incendie", "plante", "vélo", "moto",
}

# Descriptions de zones pour navigation
DIRECTION_MAP = {
    0: "à gauche",
    1: "devant vous",
    2: "à droite",
}


class DirectionReader:
    """
    Analyse les détections YOLO et l'OCR pour fournir des indications
    de direction et d'environnement aux personnes malvoyantes.
    """

    def __init__(self,
                 on_direction: Optional[callable] = None,
                 cooldown: float = 4.0):
        """
        Args:
            on_direction: Callback(text: str, priority: str) pour les annonces.
            cooldown:     Délai minimum entre deux annonces du même type (s).
        """
        self.on_direction = on_direction
        self.cooldown     = cooldown

        # Historique des annonces pour éviter les répétitions
        self._last_announcements: Dict[str, float] = {}

        # Historique des panneaux pour suivi
        self._sign_history: deque = deque(maxlen=20)

        # État du feu de circulation
        self._traffic_light_state = "unknown"  # green, red, unknown
        self._last_crossing_check = 0.0

        # Historique des conditions de traversée
        self._crossing_safe_history: deque = deque(maxlen=10)

    # ------------------------------------------------------------------ #
    #  Analyse principale                                                    #
    # ------------------------------------------------------------------ #

    def process(self, detections: List[Dict], ocr_text: str = "",
                frame_w: int = 640, frame_h: int = 480) -> List[Dict]:
        """
        Analyse les détections et le texte OCR pour générer des indications
        de direction et d'environnement.

        Args:
            detections: Liste des détections YOLO enrichies.
            ocr_text:   Texte extrait par OCR (peut contenir un panneau).
            frame_w:    Largeur de la frame.
            frame_h:    Hauteur de la frame.

        Returns:
            Liste de dicts {text: str, priority: str, type: str}.
        """
        now = time.time()
        instructions = []

        # 1. Détection et lecture de panneaux
        sign_info = self._analyze_signs(detections, ocr_text, frame_w)
        if sign_info:
            instructions.append(sign_info)

        # 2. Analyse de la sécurité de traversée
        crossing = self._analyze_crossing_safety(detections, frame_w, frame_h)
        if crossing:
            instructions.append(crossing)

        # 3. Description du chemin (obstacles et voie libre)
        path_info = self._analyze_path(detections, frame_w, frame_h)
        if path_info:
            instructions.append(path_info)

        # 4. Contexte environnemental
        env_info = self._analyze_environment(detections, frame_w, frame_h)
        if env_info:
            instructions.append(env_info)

        # Filtre par cooldown et annonce
        filtered = []
        for instr in instructions:
            key = instr.get("type", "generic")
            last = self._last_announcements.get(key, 0)
            if (now - last) >= self.cooldown:
                self._last_announcements[key] = now
                filtered.append(instr)
                if self.on_direction:
                    self.on_direction(instr["text"], instr["priority"])

        return filtered

    # ------------------------------------------------------------------ #
    #  1. Panneaux de signalisation                                         #
    # ------------------------------------------------------------------ #

    def _analyze_signs(self, detections: List[Dict], ocr_text: str,
                       frame_w: int) -> Optional[Dict]:
        """Détecte et analyse les panneaux de signalisation."""

        for det in detections:
            label = det["label_fr"]

            # Panneau STOP
            if label == "panneau stop":
                col = self._get_column(det, frame_w)
                direction = DIRECTION_MAP.get(col, "dans la scène")
                distance = self._estimate_distance(det)

                text = f"Panneau stop {direction}, {distance}."
                if ocr_text and len(ocr_text.strip()) > 2:
                    text += f" Texte visible : {ocr_text.strip()[:50]}."

                return {
                    "text": text,
                    "priority": "warning",
                    "type": "sign_stop",
                }

            # Feu de circulation
            if label == "feu de circulation":
                col = self._get_column(det, frame_w)
                direction = DIRECTION_MAP.get(col, "devant vous")
                distance = self._estimate_distance(det)

                # Essaie de déterminer la couleur du feu
                color = self._detect_traffic_light_color(det)
                self._traffic_light_state = color

                if color == "red":
                    text = f"Feu rouge {direction}, {distance}. Attendez avant de traverser."
                    priority = "warning"
                elif color == "green":
                    text = f"Feu vert {direction}, {distance}. Vous pouvez traverser prudemment."
                    priority = "info"
                else:
                    text = f"Feu de circulation {direction}, {distance}."
                    priority = "info"

                return {
                    "text": text,
                    "priority": priority,
                    "type": "sign_traffic_light",
                }

        # Texte OCR qui ressemble à un panneau de rue
        if ocr_text and self._looks_like_street_sign(ocr_text):
            text = f"Panneau détecté : {ocr_text.strip()[:60]}."
            return {
                "text": text,
                "priority": "info",
                "type": "sign_text",
            }

        return None

    def _detect_traffic_light_color(self, det: Dict) -> str:
        """
        Essaie d'estimer la couleur du feu de circulation
        basé sur la position verticale dans la bbox.
        (Heuristique simple : rouge en haut, vert en bas)
        """
        # Sans accès au pixel data ici, on retourne "unknown"
        # Le vrai traitement se fait dans process_frame()
        return "unknown"

    def detect_traffic_light_color_from_frame(self, frame: np.ndarray,
                                              bbox: Tuple) -> str:
        """
        Analyse les pixels dans la bbox pour déterminer la couleur du feu.

        Args:
            frame: Image BGR.
            bbox:  (x1, y1, x2, y2) de la détection.

        Returns:
            "red", "green", "yellow", ou "unknown".
        """
        x1, y1, x2, y2 = bbox
        roi = frame[y1:y2, x1:x2]

        if roi.size == 0:
            return "unknown"

        # Convertit en HSV
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h = roi.shape[0]

        # Divise en 3 zones (haut=rouge, milieu=jaune, bas=vert)
        top    = hsv[:h//3]
        middle = hsv[h//3:2*h//3]
        bottom = hsv[2*h//3:]

        # Mesure la luminosité moyenne de chaque zone
        top_brightness    = np.mean(top[:, :, 2]) if top.size > 0 else 0
        mid_brightness    = np.mean(middle[:, :, 2]) if middle.size > 0 else 0
        bottom_brightness = np.mean(bottom[:, :, 2]) if bottom.size > 0 else 0

        # La zone la plus lumineuse est probablement allumée
        max_brightness = max(top_brightness, mid_brightness, bottom_brightness)

        if max_brightness < 50:
            return "unknown"

        if top_brightness == max_brightness:
            return "red"
        elif mid_brightness == max_brightness:
            return "yellow"
        else:
            return "green"

    def _looks_like_street_sign(self, text: str) -> bool:
        """Heuristique pour détecter si un texte ressemble à un panneau de rue."""
        text_lower = text.strip().lower()

        # Mots-clés de panneaux
        keywords = [
            "rue", "avenue", "boulevard", "place", "impasse",
            "route", "chemin", "allée", "passage",
            "sortie", "entrée", "parking", "hôpital",
            "pharmacie", "école", "mosquée", "gare",
            "centre", "direction", "vers", "km",
            "danger", "attention", "interdit", "sens unique",
            "passage piéton", "zone", "quartier",
        ]

        for kw in keywords:
            if kw in text_lower:
                return True

        # Pattern de nom de rue : commence par une majuscule, contient des mots
        words = text.strip().split()
        if 2 <= len(words) <= 6 and words[0][0].isupper():
            return True

        return False

    # ------------------------------------------------------------------ #
    #  2. Sécurité de traversée                                             #
    # ------------------------------------------------------------------ #

    def _analyze_crossing_safety(self, detections: List[Dict],
                                  frame_w: int, frame_h: int) -> Optional[Dict]:
        """Analyse si la traversée est sûre en se basant sur le trafic visible."""
        now = time.time()

        # Ne vérifie que toutes les 3 secondes
        if (now - self._last_crossing_check) < 3.0:
            return None
        self._last_crossing_check = now

        # Véhicules au centre (devant l'utilisateur)
        center_vehicles = []
        approaching_vehicles = []

        for det in detections:
            if det["label_fr"] in TRAFFIC_OBJECTS:
                col = self._get_column(det, frame_w)
                distance = det.get("area_ratio", 0)

                if col == 1:  # Centre
                    center_vehicles.append(det)
                    if det.get("movement") == "approaching":
                        approaching_vehicles.append(det)

        # Évalue la sécurité
        if approaching_vehicles:
            vehicle = approaching_vehicles[0]
            label = vehicle["label_fr"]
            dist = self._estimate_distance(vehicle)
            return {
                "text": f"Attention : {label} en approche {dist} devant vous. Ne traversez pas maintenant.",
                "priority": "danger",
                "type": "crossing_danger",
            }

        if center_vehicles:
            count = len(center_vehicles)
            return {
                "text": f"{count} véhicule{'s' if count > 1 else ''} devant vous. Prudence pour traverser.",
                "priority": "warning",
                "type": "crossing_warning",
            }

        # Pas de véhicules proches au centre → traversée possible
        # (n'annonce que si un feu est détecté)
        has_traffic_light = any(
            d["label_fr"] == "feu de circulation" for d in detections
        )
        if has_traffic_light and self._traffic_light_state == "green":
            return {
                "text": "La voie semble dégagée devant vous. Vous pouvez traverser prudemment.",
                "priority": "info",
                "type": "crossing_safe",
            }

        return None

    # ------------------------------------------------------------------ #
    #  3. Analyse du chemin                                                 #
    # ------------------------------------------------------------------ #

    def _analyze_path(self, detections: List[Dict],
                      frame_w: int, frame_h: int) -> Optional[Dict]:
        """Analyse les obstacles sur le chemin et suggère des directions."""

        # Obstacles dans chaque colonne
        left_obstacles = []
        center_obstacles = []
        right_obstacles = []

        for det in detections:
            label = det["label_fr"]
            if label in PATH_OBSTACLES:
                col = self._get_column(det, frame_w)
                distance = det.get("area_ratio", 0)

                if distance > 0.03:  # Assez proche pour être pertinent
                    obstacle_info = {"label": label, "distance": distance}
                    if col == 0:
                        left_obstacles.append(obstacle_info)
                    elif col == 1:
                        center_obstacles.append(obstacle_info)
                    else:
                        right_obstacles.append(obstacle_info)

        # Obstacle au centre → suggérer un contournement
        if center_obstacles:
            obs = center_obstacles[0]
            dist = self._distance_text(obs["distance"])

            if not left_obstacles and not right_obstacles:
                suggestion = "Contournez par la gauche ou la droite."
            elif not left_obstacles:
                suggestion = "Contournez par la gauche, la voie est libre."
            elif not right_obstacles:
                suggestion = "Contournez par la droite, la voie est libre."
            else:
                suggestion = "Obstacles des deux côtés. Avancez prudemment."

            return {
                "text": f"Obstacle devant vous : {obs['label']}, {dist}. {suggestion}",
                "priority": "warning",
                "type": "path_obstacle",
            }

        # Voie dégagée au centre
        if (left_obstacles or right_obstacles) and not center_obstacles:
            sides = []
            if left_obstacles:
                labels = set(o["label"] for o in left_obstacles)
                sides.append(f"{', '.join(labels)} à gauche")
            if right_obstacles:
                labels = set(o["label"] for o in right_obstacles)
                sides.append(f"{', '.join(labels)} à droite")

            return {
                "text": f"Chemin dégagé devant vous. {' et '.join(sides)}.",
                "priority": "info",
                "type": "path_clear",
            }

        return None

    # ------------------------------------------------------------------ #
    #  4. Contexte environnemental                                          #
    # ------------------------------------------------------------------ #

    def _analyze_environment(self, detections: List[Dict],
                              frame_w: int, frame_h: int) -> Optional[Dict]:
        """Génère une description de l'environnement visible."""

        if len(detections) < 2:
            return None

        # Résumé par catégorie
        vehicles = [d for d in detections if d["label_fr"] in TRAFFIC_OBJECTS]
        persons  = [d for d in detections if d["label_fr"] == "personne"]
        signs    = [d for d in detections if d["label_fr"] in SIGN_OBJECTS]

        parts = []

        # Environnement routier
        if vehicles:
            v_labels = set(d["label_fr"] for d in vehicles)
            parts.append(f"Zone avec {', '.join(v_labels)}")

        # Présence de personnes
        if len(persons) > 2:
            parts.append(f"{len(persons)} personnes autour de vous")
        elif persons:
            for p in persons:
                col = self._get_column(p, frame_w)
                dist = self._estimate_distance(p)
                parts.append(f"Personne {DIRECTION_MAP.get(col, '')} {dist}")

        # Signalisation
        if signs:
            s_labels = set(d["label_fr"] for d in signs)
            parts.append(f"Signalisation : {', '.join(s_labels)}")

        if len(parts) >= 2:
            return {
                "text": ". ".join(parts) + ".",
                "priority": "info",
                "type": "environment",
            }

        return None

    # ------------------------------------------------------------------ #
    #  Description complète de l'environnement                              #
    # ------------------------------------------------------------------ #

    def describe_surroundings(self, detections: List[Dict],
                               ocr_text: str = "",
                               frame_w: int = 640,
                               frame_h: int = 480) -> str:
        """
        Génère une description complète et naturelle de l'environnement
        pour aider à l'orientation.

        Utilisée à la demande vocale "Décrire mes alentours".

        Returns:
            Description textuelle détaillée.
        """
        if not detections:
            return "Je ne détecte rien de particulier autour de vous en ce moment."

        parts = []

        # Organise par zones (gauche, centre, droite)
        left   = [d for d in detections if self._get_column(d, frame_w) == 0]
        center = [d for d in detections if self._get_column(d, frame_w) == 1]
        right  = [d for d in detections if self._get_column(d, frame_w) == 2]

        # Description par zone
        if center:
            labels = [d["label_fr"] for d in center]
            closest = center[0]
            dist = self._estimate_distance(closest)
            parts.append(f"Devant vous : {', '.join(set(labels))}, le plus proche {dist}")

        if left:
            labels = [d["label_fr"] for d in left]
            parts.append(f"À votre gauche : {', '.join(set(labels))}")

        if right:
            labels = [d["label_fr"] for d in right]
            parts.append(f"À votre droite : {', '.join(set(labels))}")

        # Sécurité
        vehicles_close = [d for d in detections
                         if d["label_fr"] in TRAFFIC_OBJECTS
                         and d.get("area_ratio", 0) > 0.05]
        if vehicles_close:
            parts.append("Attention : véhicules proches, restez vigilant")

        # Panneaux
        if ocr_text and len(ocr_text.strip()) > 3:
            parts.append(f"Texte visible : {ocr_text.strip()[:80]}")

        # Traversée
        center_traffic = [d for d in center if d["label_fr"] in TRAFFIC_OBJECTS]
        if not center_traffic:
            parts.append("La voie devant vous semble dégagée")

        return ". ".join(parts) + "."

    # ------------------------------------------------------------------ #
    #  Utilitaires                                                          #
    # ------------------------------------------------------------------ #

    def _get_column(self, det: Dict, frame_w: int) -> int:
        """Retourne la colonne (0=gauche, 1=centre, 2=droite) d'une détection."""
        x1, y1, x2, y2 = det["bbox"]
        cx = (x1 + x2) / 2
        return min(int(cx / frame_w * 3), 2)

    def _estimate_distance(self, det: Dict) -> str:
        """Estime la distance en texte à partir du ratio de surface."""
        area = det.get("area_ratio", 0)
        return self._distance_text(area)

    def _distance_text(self, area: float) -> str:
        """Convertit un ratio de surface en description de distance."""
        if area > 0.25:
            return "à moins de 1 mètre"
        elif area > 0.12:
            return "à environ 2 mètres"
        elif area > 0.05:
            return "à environ 5 mètres"
        elif area > 0.02:
            return "à une dizaine de mètres"
        else:
            return "au loin"

    def reset(self) -> None:
        """Réinitialise toutes les données temporelles."""
        self._last_announcements.clear()
        self._sign_history.clear()
        self._traffic_light_state = "unknown"
        self._crossing_safe_history.clear()


# ================================================================== #
#  Test standalone                                                      #
# ================================================================== #

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    reader = DirectionReader(
        on_direction=lambda text, prio: print(f"  [{prio.upper()}] {text}")
    )

    # Simulation de détections
    test_scenes = [
        {
            "name": "Rue avec feu et véhicule",
            "detections": [
                {"label_fr": "feu de circulation", "label_en": "traffic light",
                 "confidence": 0.85, "bbox": (280, 50, 360, 200),
                 "zone": "centre", "area_ratio": 0.05},
                {"label_fr": "voiture", "label_en": "car",
                 "confidence": 0.90, "bbox": (100, 200, 400, 450),
                 "zone": "centre", "area_ratio": 0.20, "movement": "approaching"},
            ],
        },
        {
            "name": "Obstacle sur le chemin",
            "detections": [
                {"label_fr": "chaise", "label_en": "chair",
                 "confidence": 0.80, "bbox": (250, 300, 400, 480),
                 "zone": "centre", "area_ratio": 0.08},
                {"label_fr": "personne", "label_en": "person",
                 "confidence": 0.92, "bbox": (450, 100, 550, 450),
                 "zone": "droite", "area_ratio": 0.06},
            ],
        },
    ]

    for scene in test_scenes:
        print(f"\n{'─' * 50}")
        print(f"Scène : {scene['name']}")
        results = reader.process(scene["detections"], frame_w=640, frame_h=480)
        if not results:
            print("  (Aucune instruction)")

        # Description complète
        desc = reader.describe_surroundings(scene["detections"])
        print(f"  Description : {desc}")
        reader.reset()

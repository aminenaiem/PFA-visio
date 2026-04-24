"""
narrator.py — Moteur de narration vocale enrichie pour Vision Assistant.

Logique d'annonce corrigée :
  - Annonce immédiate quand un nouvel objet apparaît
  - Annonce périodique même si la scène ne change pas (rappel)
  - Annonce d'urgence (danger) avec délai court indépendant
  - Annonce de scène complète à la demande
"""

import time
import logging
from typing import List, Dict, Optional
from collections import defaultdict, deque

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════ #
#  Tables linguistiques                                                   #
# ══════════════════════════════════════════════════════════════════════ #

ARTICLES = {
    "personne":          "une",   "voiture":          "une",
    "moto":              "une",   "chaise":           "une",
    "table":             "une",   "télévision":       "une",
    "bouteille":         "une",   "tasse":            "une",
    "fourchette":        "une",   "cuillère":         "une",
    "banane":            "une",   "pomme":            "une",
    "valise":            "une",   "souris":           "une",
    "télécommande":      "une",   "horloge":          "une",
    "porte":             "une",   "plante":           "une",
    # Masculin
    "vélo":              "un",    "bus":              "un",
    "camion":            "un",    "train":            "un",
    "avion":             "un",    "bateau":           "un",
    "banc":              "un",    "canapé":           "un",
    "lit":               "un",    "livre":            "un",
    "téléphone":         "un",    "ordinateur portable": "un",
    "clavier":           "un",    "micro-ondes":      "un",
    "four":              "un",    "réfrigérateur":    "un",
    "sac à dos":         "un",    "parapluie":        "un",
    "sac à main":        "un",    "couteau":          "un",
    "bol":               "un",    "chat":             "un",
    "chien":             "un",    "cheval":           "un",
    "oiseau":            "un",    "vase":             "un",
    "grille-pain":       "un",    "nounours":         "un",
    "sandwich":          "un",    "beignet":          "un",
    "gâteau":            "un",    "brocoli":          "un",
    "feu de circulation":"un",    "panneau stop":     "un",
    "parcmètre":         "un",    "évier":            "un",
    "skateboard":        "un",    "ballon":           "un",
    "_default":          "un",
}

# Catégories sémantiques
DANGEROUS  = {"voiture","camion","bus","moto","cheval","vélo","train"}
OBSTACLES  = {"chaise","table","banc","canapé","lit","valise","escalier",
               "porte","poubelle","borne incendie","plante"}
PERSONS    = {"personne"}
ANIMALS    = {"chien","chat","cheval","oiseau","vache","mouton","ours"}

# Seuils de distance (ratio surface objet / surface image)
DIST_LEVELS = [
    (0.25, "extrêmement proche"),
    (0.12, "très proche"),
    (0.05, "proche"),
    (0.02, "à quelques pas"),
    (0.00, "au loin"),
]

# Descriptions des 9 zones de la grille 3×3
ZONE_DESC = {
    (0,0): "en haut à gauche",   (1,0): "en haut devant vous",  (2,0): "en haut à droite",
    (0,1): "à votre gauche",     (1,1): "juste devant vous",    (2,1): "à votre droite",
    (0,2): "en bas à gauche",    (1,2): "en bas devant vous",   (2,2): "en bas à droite",
}

# Verbes de mouvement
MOVEMENT_VERBS = {
    "approaching": "qui s'approche de vous",
    "receding":    "qui s'éloigne",
    "static":      "",
    "new":         "",
}


# ══════════════════════════════════════════════════════════════════════ #
#  Narrateur                                                              #
# ══════════════════════════════════════════════════════════════════════ #

class ObjectNarrator:
    """
    Génère des descriptions vocales naturelles à partir des détections YOLO.

    Logique temporelle :
      - danger_interval  : délai minimum entre 2 alertes danger (1.5 s)
      - change_delay     : délai min avant d'annoncer un changement de scène (1.0 s)
      - repeat_interval  : délai entre répétitions périodiques (announce_interval)
    """

    def __init__(self,
                 announce_interval: float = 4.0,
                 danger_interval:   float = 1.5,
                 max_objects_desc:  int   = 4,
                 track_history:     int   = 10):
        self.announce_interval = announce_interval
        self.danger_interval   = danger_interval
        self.max_objects_desc  = max_objects_desc

        # Timers indépendants
        self._last_danger    = 0.0
        self._last_change    = 0.0   # Dernière annonce suite à un changement
        self._last_repeat    = 0.0   # Dernière annonce périodique

        # Suivi de la scène précédente
        self._prev_labels: set = set()

        # Historique de taille pour détecter le mouvement
        self._size_history: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=track_history)
        )

    # ------------------------------------------------------------------ #
    #  Point d'entrée principal                                             #
    # ------------------------------------------------------------------ #

    def process(self, detections: List[Dict],
                frame_w: int, frame_h: int) -> Optional[Dict]:
        """
        Analyse les détections et retourne une annonce si nécessaire.

        Appelé à chaque frame où des objets sont détectés.

        Returns:
            Dict {"text": str, "priority": str} ou None.
            priority : "danger" | "warning" | "info"
        """
        if not detections:
            self._prev_labels = set()
            return None

        now = time.time()

        # Enrichit et trie les détections
        enriched = [self._enrich(d, frame_w, frame_h) for d in detections]
        self._update_movement(enriched)

        # ── 1. DANGER : toujours prioritaire ──────────────────────────
        danger = self._find_danger(enriched)
        if danger and (now - self._last_danger) >= self.danger_interval:
            self._last_danger = now
            self._last_change = now
            self._last_repeat = now
            text = self._danger_message(danger)
            logger.info(f"[DANGER] {text}")
            return {"text": text, "priority": "danger"}

        # ── 2. CHANGEMENT de scène ────────────────────────────────────
        current_labels = {d["label_fr"] for d in enriched[:self.max_objects_desc]}
        scene_changed  = current_labels != self._prev_labels
        min_change_delay = 1.0   # Au moins 1 s entre 2 annonces de changement

        if scene_changed and (now - self._last_change) >= min_change_delay:
            self._prev_labels = current_labels
            self._last_change = now
            self._last_repeat = now

            # Nouveaux objets vs objets disparus
            new_objs  = current_labels - self._prev_labels if self._prev_labels else current_labels
            gone_objs = self._prev_labels - current_labels

            text, priority = self._change_message(enriched, new_objs, gone_objs)
            logger.info(f"[{priority.upper()}] {text}")
            return {"text": text, "priority": priority}

        # ── 3. RÉPÉTITION périodique (même scène) ─────────────────────
        if (now - self._last_repeat) >= self.announce_interval:
            self._last_repeat = now
            text, priority = self._info_message(enriched)
            if text:
                logger.info(f"[{priority.upper()}] {text}")
                return {"text": text, "priority": priority}

        return None

    # ------------------------------------------------------------------ #
    #  Enrichissement                                                       #
    # ------------------------------------------------------------------ #

    def _enrich(self, det: Dict, fw: int, fh: int) -> Dict:
        """Ajoute zone_9, distance, pos_desc à une détection brute."""
        x1, y1, x2, y2 = det["bbox"]
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        col = min(int(cx / fw * 3), 2)
        row = min(int(cy / fh * 3), 2)
        zone_9   = (col, row)
        pos_desc = ZONE_DESC.get(zone_9, "dans la scène")
        distance = self._dist(det.get("area_ratio", 0))
        return {**det, "zone_9": zone_9, "pos_desc": pos_desc,
                "distance": distance, "movement": det.get("movement", "new"),
                "cx": cx, "cy": cy}

    def _dist(self, area: float) -> str:
        for threshold, label in DIST_LEVELS:
            if area > threshold:
                return label
        return "au loin"

    # ------------------------------------------------------------------ #
    #  Mouvement                                                            #
    # ------------------------------------------------------------------ #

    def _update_movement(self, enriched: List[Dict]) -> None:
        """Calcule la tendance de mouvement via l'historique de taille."""
        for det in enriched:
            label = det["label_fr"]
            area  = det["area_ratio"]
            h     = self._size_history[label]
            h.append(area)
            if len(h) >= 4:
                recent = list(h)[-4:]
                trend  = recent[-1] - recent[0]
                if trend > 0.025:
                    det["movement"] = "approaching"
                elif trend < -0.025:
                    det["movement"] = "receding"
                else:
                    det["movement"] = "static"
            else:
                det["movement"] = "new"

    # ------------------------------------------------------------------ #
    #  Détection des situations                                             #
    # ------------------------------------------------------------------ #

    def _find_danger(self, enriched: List[Dict]) -> Optional[Dict]:
        """Retourne le premier objet en situation de danger, sinon None."""
        for det in enriched:
            label    = det["label_fr"]
            distance = det["distance"]
            col      = det["zone_9"][0]
            movement = det["movement"]

            # Véhicule : dangereux si proche au centre ou en approche rapide
            if label in DANGEROUS:
                if distance in ("extrêmement proche", "très proche"):
                    return det
                if movement == "approaching" and distance in ("très proche", "proche"):
                    return det

            # Obstacle solide : dangereux si extrêmement proche au centre
            if label in OBSTACLES:
                if distance == "extrêmement proche" and col == 1:
                    return det

        return None

    # ------------------------------------------------------------------ #
    #  Construction des messages                                            #
    # ------------------------------------------------------------------ #

    def _danger_message(self, det: Dict) -> str:
        """Message d'urgence pour un objet dangereux."""
        label    = det["label_fr"]
        pos      = det["pos_desc"]
        distance = det["distance"]
        movement = det["movement"]
        art      = self._article(label)

        msg = f"Danger ! {art.capitalize()} {label} {distance}, {pos}"
        if movement == "approaching":
            msg += ", et s'approche rapidement"
        return msg + " !"

    def _change_message(self, enriched: List[Dict],
                        new_objs: set, gone_objs: set) -> tuple:
        """
        Message annonçant un changement de scène.
        Retourne (texte, priorité).
        """
        parts    = []
        priority = "info"

        # Objets principaux (triés par proximité)
        top = enriched[:self.max_objects_desc]

        # Vérifie si des objets proches méritent une alerte
        close = [d for d in top
                 if d["distance"] in ("extrêmement proche","très proche","proche")
                 and d["zone_9"][0] == 1]   # Au centre
        if close:
            priority = "warning"

        # Construit la description principale
        parts.append(self._describe_group(top))

        # Ajoute le mouvement notable
        approaching = [d for d in top if d["movement"] == "approaching"]
        if approaching and priority != "warning":
            labels = self._join([d["label_fr"] for d in approaching[:2]])
            parts.append(f"{labels} s'approche")

        return ". ".join(p for p in parts if p) + ".", priority

    def _info_message(self, enriched: List[Dict]) -> tuple:
        """
        Message périodique décrivant la scène actuelle.
        Retourne (texte, priorité).
        """
        if not enriched:
            return "", "info"

        top      = enriched[:self.max_objects_desc]
        priority = "info"

        # Alerte si objet proche au centre
        for det in top:
            if (det["distance"] in ("très proche","extrêmement proche")
                    and det["zone_9"][0] == 1):
                priority = "warning"
                break

        text = self._describe_group(top)
        return text + ".", priority

    def _describe_group(self, dets: List[Dict]) -> str:
        """
        Décrit un groupe d'objets de manière naturelle.
        Regroupe par zone pour éviter les répétitions.
        """
        if not dets:
            return ""

        if len(dets) == 1:
            return self._one(dets[0])

        # Sépare centre / gauche / droite
        center = [d for d in dets if d["zone_9"][0] == 1]
        left   = [d for d in dets if d["zone_9"][0] == 0]
        right  = [d for d in dets if d["zone_9"][0] == 2]

        parts = []

        if center:
            desc = self._join([d["label_fr"] for d in center])
            dist = center[0]["distance"]
            mv   = MOVEMENT_VERBS.get(center[0]["movement"], "")
            part = f"{desc} devant vous, {dist}"
            if mv:
                part += f", {mv}"
            parts.append(part)

        if left:
            desc = self._join([d["label_fr"] for d in left])
            parts.append(f"{desc} à gauche")

        if right:
            desc = self._join([d["label_fr"] for d in right])
            parts.append(f"{desc} à droite")

        return ". ".join(parts)

    def _one(self, det: Dict) -> str:
        """Décrit un seul objet complètement."""
        label    = det["label_fr"]
        pos      = det["pos_desc"]
        distance = det["distance"]
        mv       = MOVEMENT_VERBS.get(det["movement"], "")
        art      = self._article(label)

        desc = f"{art.capitalize()} {label} {distance} {pos}"
        if mv:
            desc += f", {mv}"
        return desc

    # ------------------------------------------------------------------ #
    #  Description complète de scène                                        #
    # ------------------------------------------------------------------ #

    def describe_scene(self, detections: List[Dict],
                       frame_w: int, frame_h: int) -> str:
        """
        Génère une description complète et détaillée de la scène.
        Utilisée lors de l'appui sur la touche 'd'.
        """
        if not detections:
            return "Je ne vois rien de particulier devant moi en ce moment."

        enriched = [self._enrich(d, frame_w, frame_h) for d in detections]
        self._update_movement(enriched)
        n = len(enriched)

        intro = f"Je vois {n} objet{'s' if n > 1 else ''} en ce moment. "

        # Description détaillée objet par objet
        descriptions = []
        for det in enriched[:6]:
            label    = det["label_fr"]
            pos      = det["pos_desc"]
            distance = det["distance"]
            mv       = MOVEMENT_VERBS.get(det["movement"], "")
            art      = self._article(label)
            conf     = int(det["confidence"] * 100)

            desc = f"{art.capitalize()} {label}, {distance}, {pos}"
            if mv:
                desc += f", {mv}"
            descriptions.append(desc)

        # Avertissements de sécurité
        warnings = []
        for det in enriched:
            if det["distance"] in ("extrêmement proche","très proche"):
                label = det["label_fr"]
                pos   = det["pos_desc"]
                if det["label_fr"] in DANGEROUS:
                    warnings.append(f"Attention : {label} dangereux {pos} !")
                elif det["zone_9"][0] == 1:
                    warnings.append(f"Obstacle : {label} sur votre trajectoire.")

        result = intro + ". ".join(descriptions) + "."
        if warnings:
            result += " " + " ".join(warnings)
        return result

    # ------------------------------------------------------------------ #
    #  Utilitaires                                                          #
    # ------------------------------------------------------------------ #

    def _article(self, label: str) -> str:
        return ARTICLES.get(label, ARTICLES["_default"])

    def _join(self, items: List[str]) -> str:
        if not items:
            return ""
        unique = list(dict.fromkeys(items))   # Déduplique en gardant l'ordre
        if len(unique) == 1:
            return unique[0]
        return ", ".join(unique[:-1]) + " et " + unique[-1]

    def reset(self) -> None:
        """Réinitialise l'historique pour forcer une prochaine annonce immédiate."""
        self._size_history.clear()
        self._prev_labels  = set()
        self._last_danger  = 0.0
        self._last_change  = 0.0
        self._last_repeat  = 0.0
        logger.info("Narrateur réinitialisé.")


# ══════════════════════════════════════════════════════════════════════ #
#  Test standalone                                                        #
# ══════════════════════════════════════════════════════════════════════ #

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    narrator = ObjectNarrator(announce_interval=3.0)

    scenes = [
        # Scène 1 : chaise proche au centre
        [{"label_fr":"chaise","label_en":"chair","confidence":0.92,
          "bbox":(200,150,440,380),"zone":"centre","area_ratio":0.22}],
        # Scène 2 : voiture en approche
        [{"label_fr":"voiture","label_en":"car","confidence":0.88,
          "bbox":(100,100,540,380),"zone":"centre","area_ratio":0.35}],
        # Scène 3 : plusieurs objets
        [{"label_fr":"personne","label_en":"person","confidence":0.95,
          "bbox":(280,50,380,430),"zone":"centre","area_ratio":0.14},
         {"label_fr":"chaise",  "label_en":"chair","confidence":0.80,
          "bbox":(50,200,200,400),"zone":"gauche","area_ratio":0.06},
         {"label_fr":"bouteille","label_en":"bottle","confidence":0.75,
          "bbox":(490,250,560,430),"zone":"droite","area_ratio":0.02}],
    ]

    for i, scene in enumerate(scenes):
        print(f"\n{'─'*50}")
        print(f"Scène {i+1}")
        result = narrator.process(scene, 640, 480)
        if result:
            print(f"  Priorité : {result['priority'].upper()}")
            print(f"  Message  : {result['text']}")
        desc = narrator.describe_scene(scene, 640, 480)
        print(f"  Scène complète : {desc}")
        narrator.reset()

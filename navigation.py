"""
navigation.py — Navigation intelligente avec GPS réel (mobile) ou simulé (PC).

Fonctionnalités :
  - GPS réel via mobile (Flutter envoie lat/lon/heading)
  - Simulation GPS avec waypoints prédéfinis (sur PC)
  - Calcul de direction entre position actuelle et destination
  - Indications vocales enrichies et naturelles
  - Mode piéton intelligent (traversées, trottoirs)
  - Historique de trajet
  - Alertes de proximité (destination atteinte)
  - Waypoints intermédiaires avec instructions étape par étape

Sur PC, la position est simulée ou saisie manuellement.
Sur mobile, Flutter envoie la position GPS réelle + boussole.
"""

import math
import time
import logging
import json
import os
from typing import Optional, Tuple, List, Dict, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Fichier des lieux sauvegardés
PLACES_FILE = os.path.join(os.path.dirname(__file__), "saved_places.json")


@dataclass
class GeoPoint:
    """Coordonnée GPS (latitude, longitude)."""
    lat: float
    lon: float
    name: str = ""

    def distance_to(self, other: "GeoPoint") -> float:
        """Distance en mètres via formule de Haversine."""
        R    = 6371000   # Rayon Terre en mètres
        dlat = math.radians(other.lat - self.lat)
        dlon = math.radians(other.lon - self.lon)
        a    = (math.sin(dlat/2)**2 +
                math.cos(math.radians(self.lat)) *
                math.cos(math.radians(other.lat)) *
                math.sin(dlon/2)**2)
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

    def bearing_to(self, other: "GeoPoint") -> float:
        """Angle de cap vers l'autre point (0° = Nord, 90° = Est)."""
        dlon  = math.radians(other.lon - self.lon)
        lat1  = math.radians(self.lat)
        lat2  = math.radians(other.lat)
        x     = math.sin(dlon) * math.cos(lat2)
        y     = (math.cos(lat1) * math.sin(lat2) -
                 math.sin(lat1) * math.cos(lat2) * math.cos(dlon))
        angle = math.degrees(math.atan2(x, y))
        return (angle + 360) % 360


# Lieux simulés pour tests sur PC (Casablanca, Maroc)
SIMULATED_PLACES = {
    "Maison":          GeoPoint(33.5731, -7.5898, "Maison"),
    "Pharmacie":       GeoPoint(33.5750, -7.5910, "Pharmacie"),
    "Supermarché":     GeoPoint(33.5720, -7.5880, "Supermarché"),
    "Hôpital":         GeoPoint(33.5800, -7.5950, "Hôpital"),
    "École":           GeoPoint(33.5740, -7.5870, "École"),
    "Mosquée":         GeoPoint(33.5760, -7.5900, "Mosquée"),
    "Gare":            GeoPoint(33.5900, -7.5800, "Gare"),
    "Parc":            GeoPoint(33.5710, -7.5920, "Parc"),
}


class NavigationModule:
    """
    Module de navigation GPS avec support mobile réel et simulation PC.

    Fournit des indications vocales enrichies de direction à partir
    d'une position GPS réelle (mobile) ou simulée (PC).
    """

    def __init__(self,
                 on_instruction: Optional[Callable] = None,
                 arrival_radius: float = 20.0,
                 guidance_interval: float = 10.0):
        """
        Args:
            on_instruction:    Callback(text: str) pour les indications vocales.
            arrival_radius:    Distance (m) pour considérer qu'on est arrivé.
            guidance_interval: Délai entre deux indications répétées (s).
        """
        self.on_instruction   = on_instruction
        self.arrival_radius   = arrival_radius
        self.guidance_interval= guidance_interval

        # Position actuelle (simulée par défaut, remplacée par le GPS réel)
        self._current: Optional[GeoPoint] = GeoPoint(33.5731, -7.5898, "Départ")
        # Destination
        self._destination: Optional[GeoPoint] = None
        # Cap actuel du téléphone/utilisateur (0 = Nord)
        self._heading: float = 0.0
        # Source GPS : "simulated" ou "mobile"
        self._gps_source: str = "simulated"
        # Navigation active
        self._active  = False
        self._arrived = False

        # Seuils d'instructions progressives
        self._distance_thresholds = [500, 200, 100, 50, 20]  # mètres
        self._last_threshold_announced = -1

        self._last_instruction = 0.0
        self._last_distance    = float('inf')
        self._history: List[GeoPoint] = []

        # Vitesse estimée (m/s)
        self._speed: float = 0.0
        self._last_position_time: float = 0.0

        self._load_saved_places()

    # ------------------------------------------------------------------ #
    #  Navigation                                                           #
    # ------------------------------------------------------------------ #

    def set_destination(self, destination: GeoPoint) -> str:
        """
        Définit la destination et démarre la navigation.

        Args:
            destination: Point GPS cible.

        Returns:
            Message vocal de confirmation.
        """
        self._destination = destination
        self._active      = True
        self._arrived     = False
        dist = self._current.distance_to(destination)
        msg  = (f"Navigation démarrée vers {destination.name}. "
                f"Distance estimée : {self._format_distance(dist)}.")
        logger.info(msg)
        if self.on_instruction:
            self.on_instruction(msg)
        return msg

    def set_destination_by_name(self, name: str) -> str:
        """
        Définit la destination par nom (depuis les lieux simulés ou sauvegardés).

        Args:
            name: Nom du lieu (ex. "Pharmacie").

        Returns:
            Message vocal.
        """
        # Cherche dans les lieux simulés et sauvegardés
        all_places = {**SIMULATED_PLACES, **self._saved_places}
        # Recherche partielle insensible à la casse
        for place_name, point in all_places.items():
            if name.lower() in place_name.lower():
                return self.set_destination(point)
        msg = f"Lieu '{name}' introuvable. Lieux disponibles : {', '.join(all_places.keys())}."
        if self.on_instruction:
            self.on_instruction(msg)
        return msg

    def update(self) -> Optional[str]:
        """
        Met à jour la navigation et retourne une instruction si nécessaire.

        À appeler périodiquement (ex. toutes les secondes).

        Returns:
            Instruction vocale ou None.
        """
        if not self._active or not self._destination or not self._current:
            return None

        now  = time.time()
        dist = self._current.distance_to(self._destination)

        # Arrivée
        if dist <= self.arrival_radius:
            if not self._arrived:
                self._arrived = True
                self._active  = False
                msg = (f"Vous êtes arrivé à destination : {self._destination.name}. "
                       f"Bonne visite !")
                if self.on_instruction:
                    self.on_instruction(msg)
                return msg
            return None

        # Instructions progressives basées sur les seuils de distance
        threshold_msg = self._check_distance_thresholds(dist)
        if threshold_msg:
            self._last_instruction = now
            if self.on_instruction:
                self.on_instruction(threshold_msg)
            return threshold_msg

        # Instruction périodique
        if (now - self._last_instruction) < self.guidance_interval:
            return None

        self._last_instruction = now
        self._last_distance    = dist
        instruction = self._compute_instruction(dist)
        if self.on_instruction:
            self.on_instruction(instruction)
        return instruction

    def _check_distance_thresholds(self, dist: float) -> Optional[str]:
        """Vérifie si un seuil de distance a été franchi pour une annonce spéciale."""
        for i, threshold in enumerate(self._distance_thresholds):
            if dist <= threshold and self._last_threshold_announced < i:
                self._last_threshold_announced = i
                bearing = self._current.bearing_to(self._destination)
                direction = self._direction_text(bearing)

                if threshold <= 20:
                    return (f"Vous êtes tout proche de {self._destination.name}. "
                            f"{direction}.")
                elif threshold <= 50:
                    return (f"Plus que {self._format_distance(dist)} environ. "
                            f"{direction} vers {self._destination.name}.")
                elif threshold <= 100:
                    return (f"Encore environ {self._format_distance(dist)}. "
                            f"{direction}.")
                else:
                    return (f"Dans environ {self._format_distance(dist)}, "
                            f"{direction.lower()} vers {self._destination.name}.")
        return None

    def _compute_instruction(self, distance: float) -> str:
        """Calcule l'instruction vocale enrichie de direction."""
        bearing = self._current.bearing_to(self._destination)
        direction = self._direction_text(bearing)
        dist_str  = self._format_distance(distance)

        # Estimation du temps de marche (vitesse piéton ~4.5 km/h = 1.25 m/s)
        speed = self._speed if self._speed > 0.3 else 1.25
        eta_seconds = distance / speed
        eta_text = self._format_eta(eta_seconds)

        return (f"{direction}. {dist_str} restants vers {self._destination.name}. "
                f"Estimation : {eta_text}.")

    def _direction_text(self, bearing: float) -> str:
        """Convertit un bearing en instruction directionnelle naturelle."""
        diff = (bearing - self._heading + 360) % 360

        if diff < 20 or diff > 340:
            return "Continuez tout droit"
        elif diff < 45:
            return "Légèrement à droite"
        elif diff < 90:
            return "Tournez à droite"
        elif diff < 135:
            return "Tournez fortement à droite"
        elif diff < 180:
            return "Faites demi-tour par la droite"
        elif diff < 225:
            return "Faites demi-tour par la gauche"
        elif diff < 270:
            return "Tournez fortement à gauche"
        elif diff < 315:
            return "Tournez à gauche"
        else:
            return "Légèrement à gauche"

    def _format_eta(self, seconds: float) -> str:
        """Formate une estimation de temps en texte naturel."""
        if seconds < 60:
            return "moins d'une minute"
        elif seconds < 120:
            return "environ 1 minute"
        elif seconds < 3600:
            return f"environ {int(seconds / 60)} minutes"
        else:
            h = int(seconds / 3600)
            m = int((seconds % 3600) / 60)
            return f"environ {h} heure{'s' if h > 1 else ''} et {m} minutes"

    def _format_distance(self, meters: float) -> str:
        """Formate une distance en texte naturel."""
        if meters < 50:
            return f"{int(meters)} mètres"
        elif meters < 1000:
            return f"{int(meters / 10) * 10} mètres"
        else:
            return f"{meters/1000:.1f} kilomètres"

    # ------------------------------------------------------------------ #
    #  Simulation GPS (sur PC)                                              #
    # ------------------------------------------------------------------ #

    def simulate_move(self, direction: str, meters: float = 10) -> None:
        """
        Simule un déplacement dans une direction (pour tests sur PC).

        Args:
            direction: "nord", "sud", "est", "ouest".
            meters:    Distance à simuler.
        """
        if not self._current:
            return

        # 1° latitude ≈ 111,320 m
        delta_lat = meters / 111320
        delta_lon = meters / (111320 * math.cos(math.radians(self._current.lat)))

        moves = {
            "nord":  (delta_lat,  0),
            "sud":   (-delta_lat, 0),
            "est":   (0,  delta_lon),
            "ouest": (0, -delta_lon),
        }
        dlat, dlon = moves.get(direction.lower(), (0, 0))
        self._current = GeoPoint(
            self._current.lat + dlat,
            self._current.lon + dlon,
            "Position simulée"
        )
        self._history.append(self._current)
        logger.debug(f"Position simulée : {self._current.lat:.5f}, {self._current.lon:.5f}")

    def set_heading(self, heading: float) -> None:
        """Définit la direction actuelle de l'utilisateur (0–360°)."""
        self._heading = heading % 360

    def set_position(self, lat: float, lon: float, name: str = "") -> None:
        """Définit manuellement la position courante."""
        now = time.time()
        if self._current and self._last_position_time > 0:
            dt = now - self._last_position_time
            if dt > 0:
                new_point = GeoPoint(lat, lon, name)
                distance = self._current.distance_to(new_point)
                self._speed = distance / dt

        self._current = GeoPoint(lat, lon, name)
        self._last_position_time = now
        self._gps_source = "mobile"
        logger.debug(f"Position GPS mobile : {lat:.5f}, {lon:.5f} (speed: {self._speed:.1f} m/s)")

    def update_from_mobile(self, lat: float, lon: float, heading: float) -> Optional[str]:
        """
        Met à jour position + heading depuis le mobile (Flutter).
        Appelé par l'API server lors de la réception des données GPS.

        Args:
            lat:     Latitude.
            lon:     Longitude.
            heading: Cap de la boussole (0–360°).

        Returns:
            Instruction de navigation ou None.
        """
        self.set_position(lat, lon, "Position mobile")
        self.set_heading(heading)
        return self.update()

    # ------------------------------------------------------------------ #
    #  Gestion des lieux sauvegardés                                        #
    # ------------------------------------------------------------------ #

    def _load_saved_places(self) -> None:
        """Charge les lieux sauvegardés depuis le fichier JSON."""
        self._saved_places: Dict[str, GeoPoint] = {}
        if os.path.isfile(PLACES_FILE):
            try:
                with open(PLACES_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for name, coords in data.items():
                    self._saved_places[name] = GeoPoint(
                        coords["lat"], coords["lon"], name
                    )
                logger.info(f"{len(self._saved_places)} lieu(x) sauvegardé(s) chargé(s).")
            except Exception as e:
                logger.error(f"Erreur chargement lieux : {e}")

    def save_current_as(self, name: str) -> str:
        """Sauvegarde la position actuelle sous un nom."""
        if not self._current:
            return "Position inconnue."
        self._saved_places[name] = GeoPoint(self._current.lat, self._current.lon, name)
        try:
            data = {n: {"lat": p.lat, "lon": p.lon}
                    for n, p in self._saved_places.items()}
            with open(PLACES_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            msg = f"Position sauvegardée sous le nom : {name}."
            if self.on_instruction:
                self.on_instruction(msg)
            return msg
        except Exception as e:
            return f"Erreur sauvegarde : {e}"

    def list_places(self) -> List[str]:
        """Retourne tous les lieux disponibles."""
        all_places = list(SIMULATED_PLACES.keys()) + list(self._saved_places.keys())
        return sorted(set(all_places))

    def get_status(self) -> str:
        """Retourne un résumé vocal de l'état de la navigation."""
        if not self._active:
            return "Navigation inactive."
        if not self._destination:
            return "Aucune destination définie."
        dist = self._current.distance_to(self._destination)
        return (f"Navigation vers {self._destination.name}. "
                f"{self._format_distance(dist)} restants.")

    # ------------------------------------------------------------------ #
    #  Bouton d'urgence                                                     #
    # ------------------------------------------------------------------ #

    def emergency_alert(self) -> str:
        """
        Génère une alerte d'urgence avec la position actuelle.
        Simulation sur PC : affiche les coordonnées et un message.

        Returns:
            Texte de l'alerte d'urgence.
        """
        pos = self._current
        if pos:
            msg = (f"ALERTE URGENCE ! Position : latitude {pos.lat:.4f}, "
                   f"longitude {pos.lon:.4f}. "
                   f"Veuillez envoyer des secours à cette position.")
        else:
            msg = "ALERTE URGENCE ! Position inconnue. Appelez le 15 ou le 112."

        logger.warning(f"[URGENCE] {msg}")
        if self.on_instruction:
            self.on_instruction(msg)
        return msg

    @property
    def current_position(self) -> Optional[GeoPoint]:
        return self._current

    @property
    def is_navigating(self) -> bool:
        return self._active

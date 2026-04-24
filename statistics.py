"""
statistics.py — Statistiques d'utilisation et suggestions personnalisées.

Fonctionnalités :
  - Historique des objets détectés et textes lus
  - Analyse des habitudes (heures d'utilisation, objets fréquents)
  - Suggestions personnalisées automatiques
  - Export des statistiques (JSON)
"""

import sqlite3
import json
import os
import logging
import time
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from collections import Counter

logger = logging.getLogger(__name__)

STATS_DB = os.path.join(os.path.dirname(__file__), "vision_assistant.db")


class StatisticsManager:
    """
    Gère les statistiques d'utilisation et génère des suggestions.
    """

    def __init__(self):
        self._init_tables()

    def _init_tables(self) -> None:
        """Crée les tables de statistiques si elles n'existent pas."""
        conn = sqlite3.connect(STATS_DB)
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS usage_sessions (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                started_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                ended_at   DATETIME,
                duration_s INTEGER
            );

            CREATE TABLE IF NOT EXISTS object_stats (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                label      TEXT NOT NULL,
                zone       TEXT,
                session_id INTEGER,
                seen_at    DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS ocr_stats (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                text_length INTEGER,
                language    TEXT,
                translated  INTEGER DEFAULT 0,
                session_id  INTEGER,
                read_at     DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS audio_stats (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT,
                session_id INTEGER,
                heard_at   DATETIME DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS suggestions_shown (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                suggestion  TEXT,
                accepted    INTEGER DEFAULT 0,
                shown_at    DATETIME DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.commit()
        conn.close()

        # Démarre une nouvelle session
        self._session_id = self._start_session()

    def _start_session(self) -> int:
        """Enregistre le début d'une session."""
        conn = sqlite3.connect(STATS_DB)
        cur  = conn.execute("INSERT INTO usage_sessions DEFAULT VALUES")
        sid  = cur.lastrowid
        conn.commit()
        conn.close()
        return sid

    def end_session(self) -> None:
        """Enregistre la fin de la session courante."""
        conn = sqlite3.connect(STATS_DB)
        conn.execute("""
            UPDATE usage_sessions
            SET ended_at   = CURRENT_TIMESTAMP,
                duration_s = CAST((julianday(CURRENT_TIMESTAMP)
                                   - julianday(started_at)) * 86400 AS INTEGER)
            WHERE id = ?
        """, (self._session_id,))
        conn.commit()
        conn.close()

    # ------------------------------------------------------------------ #
    #  Enregistrement des événements                                        #
    # ------------------------------------------------------------------ #

    def log_detection(self, label: str, zone: str = "") -> None:
        """Enregistre une détection d'objet."""
        try:
            conn = sqlite3.connect(STATS_DB)
            conn.execute(
                "INSERT INTO object_stats (label, zone, session_id) VALUES (?,?,?)",
                (label, zone, self._session_id)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.debug(f"log_detection : {e}")

    def log_ocr(self, text: str, language: str = "fr", translated: bool = False) -> None:
        """Enregistre une lecture OCR."""
        try:
            conn = sqlite3.connect(STATS_DB)
            conn.execute(
                "INSERT INTO ocr_stats (text_length, language, translated, session_id) VALUES (?,?,?,?)",
                (len(text), language, int(translated), self._session_id)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.debug(f"log_ocr : {e}")

    def log_audio_event(self, event_type: str) -> None:
        """Enregistre un événement audio détecté."""
        try:
            conn = sqlite3.connect(STATS_DB)
            conn.execute(
                "INSERT INTO audio_stats (event_type, session_id) VALUES (?,?)",
                (event_type, self._session_id)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.debug(f"log_audio : {e}")

    # ------------------------------------------------------------------ #
    #  Analyse et statistiques                                              #
    # ------------------------------------------------------------------ #

    def get_top_objects(self, limit: int = 10,
                        days: int = 7) -> List[Tuple[str, int]]:
        """
        Retourne les objets les plus détectés sur les N derniers jours.

        Returns:
            Liste de (label, count) triée par fréquence décroissante.
        """
        since = (datetime.now() - timedelta(days=days)).isoformat()
        try:
            conn = sqlite3.connect(STATS_DB)
            rows = conn.execute("""
                SELECT label, COUNT(*) as cnt
                FROM object_stats
                WHERE seen_at >= ?
                GROUP BY label
                ORDER BY cnt DESC
                LIMIT ?
            """, (since, limit)).fetchall()
            conn.close()
            return [(r[0], r[1]) for r in rows]
        except Exception:
            return []

    def get_usage_summary(self) -> Dict:
        """Retourne un résumé global de l'utilisation."""
        try:
            conn = sqlite3.connect(STATS_DB)

            total_sessions = conn.execute(
                "SELECT COUNT(*) FROM usage_sessions"
            ).fetchone()[0]

            total_detections = conn.execute(
                "SELECT COUNT(*) FROM object_stats"
            ).fetchone()[0]

            total_ocr = conn.execute(
                "SELECT COUNT(*) FROM ocr_stats"
            ).fetchone()[0]

            total_translated = conn.execute(
                "SELECT COUNT(*) FROM ocr_stats WHERE translated=1"
            ).fetchone()[0]

            avg_session = conn.execute(
                "SELECT AVG(duration_s) FROM usage_sessions WHERE duration_s IS NOT NULL"
            ).fetchone()[0] or 0

            conn.close()

            return {
                "sessions":         total_sessions,
                "detections_total": total_detections,
                "ocr_total":        total_ocr,
                "translations":     total_translated,
                "avg_session_min":  round(avg_session / 60, 1),
            }
        except Exception as e:
            logger.error(f"get_usage_summary : {e}")
            return {}

    def get_peak_hours(self) -> Dict[int, int]:
        """Retourne les heures d'utilisation les plus fréquentes."""
        try:
            conn = sqlite3.connect(STATS_DB)
            rows = conn.execute("""
                SELECT CAST(strftime('%H', started_at) AS INTEGER) as hour,
                       COUNT(*) as cnt
                FROM usage_sessions
                GROUP BY hour
                ORDER BY hour
            """).fetchall()
            conn.close()
            return {r[0]: r[1] for r in rows}
        except Exception:
            return {}

    # ------------------------------------------------------------------ #
    #  Suggestions personnalisées                                           #
    # ------------------------------------------------------------------ #

    def get_suggestions(self) -> List[str]:
        """
        Génère des suggestions personnalisées basées sur l'historique.

        Returns:
            Liste de suggestions vocales à présenter à l'utilisateur.
        """
        suggestions = []

        top_objects = self.get_top_objects(days=7)
        summary     = self.get_usage_summary()

        # Suggestion : traduction automatique si beaucoup de textes en anglais
        try:
            conn = sqlite3.connect(STATS_DB)
            en_count = conn.execute(
                "SELECT COUNT(*) FROM ocr_stats WHERE language='en' AND translated=0"
            ).fetchone()[0]
            conn.close()
            if en_count > 5:
                suggestions.append(
                    "Vous lisez souvent du texte en anglais sans traduire. "
                    "Souhaitez-vous activer la traduction automatique ?"
                )
        except Exception:
            pass

        # Suggestion : objet fréquent
        if top_objects:
            label, count = top_objects[0]
            if count > 20:
                suggestions.append(
                    f"Vous rencontrez souvent des {label}s. "
                    f"Je les signalerai en priorité."
                )

        # Suggestion : sessions courtes → vitesse TTS peut-être trop lente
        if summary.get("avg_session_min", 0) < 2 and summary.get("sessions", 0) > 5:
            suggestions.append(
                "Vos sessions sont courtes. "
                "Souhaitez-vous augmenter la vitesse de lecture ?"
            )

        # Suggestion : utilisation régulière
        if summary.get("sessions", 0) > 10:
            suggestions.append(
                "Vous utilisez Vision Assistant régulièrement. "
                "N'oubliez pas de configurer vos lieux favoris pour la navigation."
            )

        return suggestions

    def vocal_summary(self) -> str:
        """
        Génère un résumé vocal de l'utilisation.

        Returns:
            Texte à prononcer.
        """
        summary = self.get_usage_summary()
        top     = self.get_top_objects(limit=3)

        parts = [f"Résumé de vos statistiques."]

        if summary:
            parts.append(
                f"Vous avez utilisé l'assistant {summary.get('sessions', 0)} fois."
            )
            parts.append(
                f"{summary.get('detections_total', 0)} objets ont été détectés au total."
            )
            parts.append(
                f"{summary.get('ocr_total', 0)} textes ont été lus."
            )

        if top:
            labels = ", ".join(f"{l} ({c} fois)" for l, c in top)
            parts.append(f"Objets les plus fréquents : {labels}.")

        return " ".join(parts)

    def export_json(self, path: str = "statistics_export.json") -> str:
        """
        Exporte toutes les statistiques en JSON.

        Args:
            path: Chemin du fichier de sortie.

        Returns:
            Message de confirmation.
        """
        data = {
            "generated_at":  datetime.now().isoformat(),
            "summary":       self.get_usage_summary(),
            "top_objects":   self.get_top_objects(days=30),
            "peak_hours":    self.get_peak_hours(),
            "suggestions":   self.get_suggestions(),
        }
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            msg = f"Statistiques exportées dans {path}."
            logger.info(msg)
            return msg
        except Exception as e:
            return f"Erreur export : {e}"

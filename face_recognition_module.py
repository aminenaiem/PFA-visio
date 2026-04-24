"""
face_recognition_module.py — Reconnaissance faciale avancée avec base de données enrichie.

Fonctionnalités :
  - Détection de visages via OpenCV Haar Cascade (hors-ligne, rapide)
  - Encodage et stockage de visages connus dans SQLite (base locale sécurisée)
  - Multi-encodages par personne (plusieurs photos → meilleure précision)
  - Identification des personnes connues en temps réel
  - Gestion des relations (parent, ami, voisin, collègue...)
  - Groupes de contacts (Famille, Amis, Collègues...)
  - Historique des interactions (quand/où une personne a été vue)
  - Messages d'accueil personnalisés
  - CRUD complet + Export/Import
  - Aucune donnée envoyée à l'extérieur

Dépendances :
    pip install opencv-python numpy
    pip install face-recognition  (optionnel, meilleure précision)
"""

import cv2
import numpy as np
import sqlite3
import os
import logging
import time
import json
from typing import List, Dict, Optional, Tuple
from datetime import datetime

logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(__file__), "faces.db")
FACES_IMG_DIR = os.path.join(os.path.dirname(__file__), "faces_images")

# Détecteur Haar (intégré dans OpenCV, aucune installation)
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Tentative d'import de face_recognition (optionnel, plus précis)
try:
    import face_recognition as fr
    FACE_REC_AVAILABLE = True
    logger.info("Module face_recognition disponible (haute précision).")
except ImportError:
    FACE_REC_AVAILABLE = False
    logger.info("face_recognition absent — mode Haar Cascade (détection seule).")

# Groupes par défaut
DEFAULT_GROUPS = ["Famille", "Amis", "Collègues", "Voisins", "Autres"]

# Relations prédéfinies
RELATIONSHIPS = [
    "parent", "enfant", "conjoint", "frère/sœur",
    "ami", "collègue", "voisin", "médecin",
    "aidant", "inconnu", "autre",
]


class FaceRecognizer:
    """
    Reconnaissance faciale locale avec base de données SQLite enrichie.

    Mode haute précision  : face_recognition (dlib) — pip install face-recognition
    Mode détection simple : OpenCV Haar Cascade (intégré)
    """

    def __init__(self,
                 on_recognized: Optional[callable] = None,
                 confidence_threshold: float = 0.5,
                 announce_interval:    float = 5.0):
        """
        Args:
            on_recognized:        Callback(name: str, confidence: float).
            confidence_threshold: Seuil de confiance (0–1).
            announce_interval:    Délai min entre 2 annonces de la même personne (s).
        """
        self.on_recognized        = on_recognized
        self.confidence_threshold = confidence_threshold
        self.announce_interval    = announce_interval

        self._detector      = cv2.CascadeClassifier(HAAR_PATH)
        self._known_faces:  List[Dict] = []   # [{id, name, encodings, greeting, ...}]
        self._last_seen:    Dict[str, float] = {}

        os.makedirs(FACES_IMG_DIR, exist_ok=True)
        self._init_db()
        self._load_known_faces()

    # ------------------------------------------------------------------ #
    #  Base de données                                                      #
    # ------------------------------------------------------------------ #

    def _init_db(self) -> None:
        """Initialise la base SQLite enrichie pour stocker les visages."""
        conn = sqlite3.connect(DB_PATH)
        conn.execute("PRAGMA foreign_keys = ON")

        # Table principale des personnes
        conn.execute("""
            CREATE TABLE IF NOT EXISTS known_faces (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                name          TEXT NOT NULL,
                relationship  TEXT DEFAULT '',
                group_name    TEXT DEFAULT 'Autres',
                phone         TEXT DEFAULT '',
                notes         TEXT DEFAULT '',
                greeting      TEXT DEFAULT '',
                favorite      INTEGER DEFAULT 0,
                times_seen    INTEGER DEFAULT 0,
                last_seen_at  DATETIME,
                added_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at    DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # ── Migration : ajouter les colonnes manquantes à la table existante ──
        existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(known_faces)").fetchall()}
        new_columns = {
            "relationship": "TEXT DEFAULT ''",
            "group_name":   "TEXT DEFAULT 'Autres'",
            "phone":        "TEXT DEFAULT ''",
            "notes":        "TEXT DEFAULT ''",
            "greeting":     "TEXT DEFAULT ''",
            "favorite":     "INTEGER DEFAULT 0",
            "times_seen":   "INTEGER DEFAULT 0",
            "last_seen_at": "DATETIME",
            "added_at":     "DATETIME DEFAULT CURRENT_TIMESTAMP",
            "updated_at":   "DATETIME DEFAULT CURRENT_TIMESTAMP",
        }
        for col_name, col_def in new_columns.items():
            if col_name not in existing_cols:
                try:
                    conn.execute(f"ALTER TABLE known_faces ADD COLUMN {col_name} {col_def}")
                    logger.info(f"Colonne ajoutée : known_faces.{col_name}")
                except Exception:
                    pass  # Colonne existe déjà

        # Table des encodages (multi-encodages par personne)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS face_encodings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                face_id    INTEGER NOT NULL,
                encoding   TEXT NOT NULL,
                image_path TEXT,
                added_at   DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (face_id) REFERENCES known_faces(id) ON DELETE CASCADE
            )
        """)

        # Table historique d'interactions
        conn.execute("""
            CREATE TABLE IF NOT EXISTS face_history (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                face_id  INTEGER,
                name     TEXT,
                seen_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
                location TEXT DEFAULT '',
                FOREIGN KEY (face_id) REFERENCES known_faces(id) ON DELETE SET NULL
            )
        """)

        # Migration : copier les encodages de l'ancien schéma vers face_encodings
        self._migrate_legacy(conn)

        conn.commit()
        conn.close()
        logger.info("Base de données des visages initialisée (schéma enrichi).")

    def _migrate_legacy(self, conn: sqlite3.Connection) -> None:
        """Migre les données de l'ancien schéma si nécessaire."""
        try:
            # Vérifie si l'ancien schéma a la colonne 'encoding' directement
            cursor = conn.execute("PRAGMA table_info(known_faces)")
            columns = {row[1] for row in cursor.fetchall()}

            if "encoding" in columns:
                # Ancien schéma détecté — migrer les encodages
                logger.info("Migration de l'ancien schéma détectée...")
                rows = conn.execute(
                    "SELECT id, name, encoding, image_path FROM known_faces WHERE encoding IS NOT NULL"
                ).fetchall()

                for row_id, name, enc_json, img_path in rows:
                    if enc_json:
                        # Vérifie que l'encodage n'est pas déjà dans face_encodings
                        existing = conn.execute(
                            "SELECT COUNT(*) FROM face_encodings WHERE face_id = ?",
                            (row_id,)
                        ).fetchone()[0]
                        if existing == 0:
                            conn.execute(
                                "INSERT INTO face_encodings (face_id, encoding, image_path) VALUES (?, ?, ?)",
                                (row_id, enc_json, img_path)
                            )

                # Supprime l'ancienne colonne encoding (SQLite ne supporte pas DROP COLUMN avant 3.35)
                # On laisse la colonne en place mais on ne l'utilise plus
                logger.info(f"Migration terminée : {len(rows)} encodage(s) migré(s).")
        except Exception as e:
            logger.debug(f"Migration check : {e}")

    def _load_known_faces(self) -> None:
        """Charge les visages connus avec leurs encodages depuis la base de données."""
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT id, name, relationship, group_name, greeting, favorite,
                   times_seen, last_seen_at
            FROM known_faces
            ORDER BY favorite DESC, times_seen DESC
        """).fetchall()

        self._known_faces = []
        for row in rows:
            face_id = row["id"]
            # Charge tous les encodages de cette personne
            encodings_rows = conn.execute(
                "SELECT encoding, image_path FROM face_encodings WHERE face_id = ?",
                (face_id,)
            ).fetchall()

            encodings = []
            image_paths = []
            for enc_row in encodings_rows:
                if enc_row["encoding"] and FACE_REC_AVAILABLE:
                    try:
                        encoding = np.array(json.loads(enc_row["encoding"]))
                        encodings.append(encoding)
                        image_paths.append(enc_row["image_path"] or "")
                    except Exception:
                        pass

            self._known_faces.append({
                "id":           face_id,
                "name":         row["name"],
                "relationship": row["relationship"] or "",
                "group_name":   row["group_name"] or "Autres",
                "greeting":     row["greeting"] or "",
                "favorite":     bool(row["favorite"]),
                "times_seen":   row["times_seen"] or 0,
                "last_seen_at": row["last_seen_at"],
                "encodings":    encodings,
                "image_paths":  image_paths,
            })

        conn.close()
        logger.info(f"{len(self._known_faces)} visage(s) connu(s) chargé(s).")

    # ------------------------------------------------------------------ #
    #  CRUD : Enregistrement                                                 #
    # ------------------------------------------------------------------ #

    def register_face(self, frame: np.ndarray, name: str,
                      relationship: str = "", group_name: str = "Autres",
                      phone: str = "", notes: str = "",
                      greeting: str = "") -> bool:
        """
        Enregistre le visage détecté dans la frame pour la personne 'name'.

        Args:
            frame:        Image BGR OpenCV contenant le visage.
            name:         Nom de la personne.
            relationship: Relation (parent, ami, voisin...).
            group_name:   Groupe (Famille, Amis...).
            phone:        Numéro de téléphone.
            notes:        Notes libres.
            greeting:     Message d'accueil personnalisé.

        Returns:
            True si l'enregistrement a réussi.
        """
        encoding_json = None

        if FACE_REC_AVAILABLE:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            encodings = fr.face_encodings(rgb)
            if not encodings:
                logger.warning("Aucun visage détecté pour l'enregistrement.")
                return False
            encoding_json = json.dumps(encodings[0].tolist())

        # Sauvegarde l'image
        timestamp = int(time.time())
        img_filename = f"{name.replace(' ', '_')}_{timestamp}.jpg"
        img_path = os.path.join(FACES_IMG_DIR, img_filename)

        # Essaie de cropper le visage uniquement
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)
        )
        if len(faces) > 0:
            x, y, w, h = faces[0]
            # Agrandit le crop de 30% pour contexte
            margin = int(max(w, h) * 0.3)
            fy, fx = frame.shape[:2]
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(fx, x + w + margin)
            y2 = min(fy, y + h + margin)
            face_crop = frame[y1:y2, x1:x2]
            cv2.imwrite(img_path, face_crop)
        else:
            cv2.imwrite(img_path, frame)

        # Enregistre en base
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("PRAGMA foreign_keys = ON")

            # Vérifie si la personne existe déjà
            existing = conn.execute(
                "SELECT id FROM known_faces WHERE name = ?", (name,)
            ).fetchone()

            if existing:
                face_id = existing[0]
                # Met à jour les infos
                conn.execute("""
                    UPDATE known_faces SET
                        relationship = CASE WHEN ? != '' THEN ? ELSE relationship END,
                        group_name   = CASE WHEN ? != 'Autres' THEN ? ELSE group_name END,
                        phone        = CASE WHEN ? != '' THEN ? ELSE phone END,
                        notes        = CASE WHEN ? != '' THEN ? ELSE notes END,
                        greeting     = CASE WHEN ? != '' THEN ? ELSE greeting END,
                        updated_at   = CURRENT_TIMESTAMP
                    WHERE id = ?
                """, (relationship, relationship, group_name, group_name,
                      phone, phone, notes, notes, greeting, greeting, face_id))
            else:
                # Nouvelle personne
                cursor = conn.execute("""
                    INSERT INTO known_faces
                        (name, relationship, group_name, phone, notes, greeting)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (name, relationship, group_name, phone, notes, greeting))
                face_id = cursor.lastrowid

            # Ajoute l'encodage (un de plus pour cette personne)
            if encoding_json:
                conn.execute("""
                    INSERT INTO face_encodings (face_id, encoding, image_path)
                    VALUES (?, ?, ?)
                """, (face_id, encoding_json, img_path))

            conn.commit()
            conn.close()
            self._load_known_faces()
            logger.info(f"Visage enregistré : {name} (id={face_id})")
            return True

        except Exception as e:
            logger.error(f"Erreur enregistrement visage : {e}")
            return False

    def update_face(self, face_id: int, **kwargs) -> bool:
        """
        Met à jour les informations d'un visage.

        Args:
            face_id: ID de la personne.
            **kwargs: Champs à mettre à jour (name, relationship, group_name,
                     phone, notes, greeting, favorite).

        Returns:
            True si succès.
        """
        allowed = {"name", "relationship", "group_name", "phone",
                   "notes", "greeting", "favorite"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}

        if not updates:
            return False

        try:
            conn = sqlite3.connect(DB_PATH)
            set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
            values = list(updates.values()) + [face_id]
            conn.execute(
                f"UPDATE known_faces SET {set_clause}, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                values
            )
            conn.commit()
            conn.close()
            self._load_known_faces()
            logger.info(f"Visage mis à jour : id={face_id}, {updates}")
            return True
        except Exception as e:
            logger.error(f"Erreur mise à jour visage : {e}")
            return False

    def delete_face(self, face_id: int = None, name: str = None) -> bool:
        """
        Supprime un visage de la base (par ID ou par nom).

        Args:
            face_id: ID de la personne.
            name:    Nom de la personne (si face_id non fourni).

        Returns:
            True si succès.
        """
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("PRAGMA foreign_keys = ON")

            if face_id:
                # Supprime les images associées
                paths = conn.execute(
                    "SELECT image_path FROM face_encodings WHERE face_id = ?",
                    (face_id,)
                ).fetchall()
                for (path,) in paths:
                    if path and os.path.isfile(path):
                        os.remove(path)

                conn.execute("DELETE FROM known_faces WHERE id = ?", (face_id,))
            elif name:
                row = conn.execute(
                    "SELECT id FROM known_faces WHERE name = ?", (name,)
                ).fetchone()
                if row:
                    face_id = row[0]
                    paths = conn.execute(
                        "SELECT image_path FROM face_encodings WHERE face_id = ?",
                        (face_id,)
                    ).fetchall()
                    for (path,) in paths:
                        if path and os.path.isfile(path):
                            os.remove(path)
                    conn.execute("DELETE FROM known_faces WHERE id = ?", (face_id,))
                else:
                    conn.close()
                    return False
            else:
                conn.close()
                return False

            conn.commit()
            conn.close()
            self._load_known_faces()
            logger.info(f"Visage supprimé : id={face_id}")
            return True
        except Exception as e:
            logger.error(f"Erreur suppression : {e}")
            return False

    def add_encoding(self, face_id: int, frame: np.ndarray) -> bool:
        """
        Ajoute un encodage supplémentaire pour une personne existante.
        Plus il y a d'encodages dans différentes conditions, meilleure est la précision.

        Args:
            face_id: ID de la personne.
            frame:   Image BGR contenant le visage.

        Returns:
            True si succès.
        """
        if not FACE_REC_AVAILABLE:
            logger.warning("face_recognition non disponible pour ajouter un encodage.")
            return False

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        encodings = fr.face_encodings(rgb)
        if not encodings:
            return False

        encoding_json = json.dumps(encodings[0].tolist())

        # Sauvegarde l'image
        timestamp = int(time.time())
        img_path = os.path.join(FACES_IMG_DIR, f"face_{face_id}_{timestamp}.jpg")
        cv2.imwrite(img_path, frame)

        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute(
                "INSERT INTO face_encodings (face_id, encoding, image_path) VALUES (?, ?, ?)",
                (face_id, encoding_json, img_path)
            )
            conn.commit()
            conn.close()
            self._load_known_faces()
            logger.info(f"Encodage ajouté pour face_id={face_id}")
            return True
        except Exception as e:
            logger.error(f"Erreur ajout encodage : {e}")
            return False

    # ------------------------------------------------------------------ #
    #  CRUD : Lecture                                                        #
    # ------------------------------------------------------------------ #

    def list_faces(self, group: str = None) -> List[Dict]:
        """
        Liste tous les visages connus, optionnellement filtrés par groupe.

        Args:
            group: Nom du groupe pour filtrer (None = tous).

        Returns:
            Liste de dicts avec les infos de chaque personne.
        """
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row

        if group:
            rows = conn.execute(
                "SELECT * FROM known_faces WHERE group_name = ? ORDER BY favorite DESC, name",
                (group,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM known_faces ORDER BY favorite DESC, name"
            ).fetchall()

        results = []
        for row in rows:
            face_id = row["id"]
            # Compte les encodages
            enc_count = conn.execute(
                "SELECT COUNT(*) FROM face_encodings WHERE face_id = ?",
                (face_id,)
            ).fetchone()[0]

            # Première image
            first_img = conn.execute(
                "SELECT image_path FROM face_encodings WHERE face_id = ? LIMIT 1",
                (face_id,)
            ).fetchone()

            results.append({
                "id":           face_id,
                "name":         row["name"],
                "relationship": row["relationship"] or "",
                "group_name":   row["group_name"] or "Autres",
                "phone":        row["phone"] or "",
                "notes":        row["notes"] or "",
                "greeting":     row["greeting"] or "",
                "favorite":     bool(row["favorite"]),
                "times_seen":   row["times_seen"] or 0,
                "last_seen_at": row["last_seen_at"],
                "added_at":     row["added_at"],
                "encoding_count": enc_count,
                "image_path":   first_img["image_path"] if first_img else None,
            })

        conn.close()
        return results

    def get_face(self, face_id: int) -> Optional[Dict]:
        """Récupère les détails complets d'un visage."""
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row

        row = conn.execute(
            "SELECT * FROM known_faces WHERE id = ?", (face_id,)
        ).fetchone()

        if not row:
            conn.close()
            return None

        # Encodages
        encodings = conn.execute(
            "SELECT id, image_path, added_at FROM face_encodings WHERE face_id = ?",
            (face_id,)
        ).fetchall()

        # Historique
        history = conn.execute("""
            SELECT seen_at, location FROM face_history
            WHERE face_id = ? ORDER BY seen_at DESC LIMIT 20
        """, (face_id,)).fetchall()

        conn.close()

        return {
            "id":           row["id"],
            "name":         row["name"],
            "relationship": row["relationship"] or "",
            "group_name":   row["group_name"] or "Autres",
            "phone":        row["phone"] or "",
            "notes":        row["notes"] or "",
            "greeting":     row["greeting"] or "",
            "favorite":     bool(row["favorite"]),
            "times_seen":   row["times_seen"] or 0,
            "last_seen_at": row["last_seen_at"],
            "added_at":     row["added_at"],
            "updated_at":   row["updated_at"],
            "encodings":    [{"id": e["id"], "image_path": e["image_path"],
                             "added_at": e["added_at"]} for e in encodings],
            "history":      [{"seen_at": h["seen_at"], "location": h["location"] or ""}
                            for h in history],
        }

    def search_faces(self, query: str) -> List[Dict]:
        """Recherche par nom, relation ou groupe."""
        q = f"%{query}%"
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute("""
            SELECT * FROM known_faces
            WHERE name LIKE ? OR relationship LIKE ? OR group_name LIKE ? OR notes LIKE ?
            ORDER BY favorite DESC, name
        """, (q, q, q, q)).fetchall()
        conn.close()
        return [dict(row) for row in rows]

    def list_groups(self) -> List[Dict]:
        """Retourne les groupes avec le nombre de personnes."""
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute("""
            SELECT group_name, COUNT(*) as count
            FROM known_faces
            GROUP BY group_name
            ORDER BY count DESC
        """).fetchall()
        conn.close()

        groups = [{"name": r[0] or "Autres", "count": r[1]} for r in rows]

        # Ajoute les groupes par défaut vides
        existing = {g["name"] for g in groups}
        for g in DEFAULT_GROUPS:
            if g not in existing:
                groups.append({"name": g, "count": 0})

        return groups

    def get_history(self, face_id: int = None, limit: int = 50) -> List[Dict]:
        """Retourne l'historique des interactions."""
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row

        if face_id:
            rows = conn.execute("""
                SELECT fh.*, kf.name FROM face_history fh
                LEFT JOIN known_faces kf ON fh.face_id = kf.id
                WHERE fh.face_id = ?
                ORDER BY fh.seen_at DESC LIMIT ?
            """, (face_id, limit)).fetchall()
        else:
            rows = conn.execute("""
                SELECT fh.*, kf.name FROM face_history fh
                LEFT JOIN known_faces kf ON fh.face_id = kf.id
                ORDER BY fh.seen_at DESC LIMIT ?
            """, (limit,)).fetchall()

        conn.close()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------ #
    #  Export / Import                                                       #
    # ------------------------------------------------------------------ #

    def export_database(self, path: str = None) -> str:
        """
        Exporte la base de visages en JSON (sans les encodages binaires).

        Returns:
            Chemin du fichier exporté.
        """
        if not path:
            path = os.path.join(os.path.dirname(__file__), "faces_export.json")

        faces = self.list_faces()
        data = {
            "exported_at": datetime.now().isoformat(),
            "faces_count": len(faces),
            "faces":       faces,
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"Base de visages exportée : {path}")
        return path

    def import_database(self, path: str) -> int:
        """
        Importe des visages depuis un fichier JSON.

        Returns:
            Nombre de visages importés.
        """
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            count = 0
            for face in data.get("faces", []):
                conn = sqlite3.connect(DB_PATH)
                existing = conn.execute(
                    "SELECT id FROM known_faces WHERE name = ?",
                    (face["name"],)
                ).fetchone()

                if not existing:
                    conn.execute("""
                        INSERT INTO known_faces
                            (name, relationship, group_name, phone, notes, greeting, favorite)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (face["name"], face.get("relationship", ""),
                          face.get("group_name", "Autres"),
                          face.get("phone", ""), face.get("notes", ""),
                          face.get("greeting", ""), face.get("favorite", 0)))
                    count += 1

                conn.commit()
                conn.close()

            self._load_known_faces()
            logger.info(f"{count} visage(s) importé(s) depuis {path}")
            return count
        except Exception as e:
            logger.error(f"Erreur import : {e}")
            return 0

    # ------------------------------------------------------------------ #
    #  Détection et reconnaissance                                          #
    # ------------------------------------------------------------------ #

    def process(self, frame: np.ndarray) -> List[Dict]:
        """
        Détecte et identifie les visages dans une image.

        Args:
            frame: Image BGR OpenCV.

        Returns:
            Liste de dicts {name, confidence, bbox, known, greeting, relationship, group}.
        """
        results = []
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Détection Haar
        faces = self._detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5,
            minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) == 0:
            return []

        # Reconnaissance avec face_recognition si disponible
        if FACE_REC_AVAILABLE and self._known_faces:
            rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            locations = [(y, x+w, y+h, x) for (x, y, w, h) in faces]
            encodings = fr.face_encodings(rgb, locations)

            for (x, y, w, h), encoding in zip(faces, encodings):
                name, confidence, face_data = self._match(encoding)
                result = {
                    "name":         name,
                    "confidence":   confidence,
                    "bbox":         (x, y, x+w, y+h),
                    "known":        name != "Inconnu",
                    "greeting":     face_data.get("greeting", "") if face_data else "",
                    "relationship": face_data.get("relationship", "") if face_data else "",
                    "group":        face_data.get("group_name", "") if face_data else "",
                    "face_id":      face_data.get("id") if face_data else None,
                }
                results.append(result)
                self._announce(result)
        else:
            # Mode détection simple (sans reconnaissance)
            for (x, y, w, h) in faces:
                result = {
                    "name":         "Inconnu",
                    "confidence":   0.0,
                    "bbox":         (x, y, x+w, y+h),
                    "known":        False,
                    "greeting":     "",
                    "relationship": "",
                    "group":        "",
                    "face_id":      None,
                }
                results.append(result)
                self._announce(result)

        return results

    def _match(self, encoding: np.ndarray) -> Tuple[str, float, Optional[Dict]]:
        """Compare un encodage aux visages connus (multi-encodages)."""
        if not self._known_faces:
            return "Inconnu", 0.0, None

        best_name      = "Inconnu"
        best_conf      = 0.0
        best_face_data = None

        for face in self._known_faces:
            if not face["encodings"]:
                continue

            # Compare à tous les encodages de cette personne
            distances = fr.face_distance(face["encodings"], encoding)
            min_distance = float(np.min(distances))
            confidence   = max(0.0, 1.0 - min_distance)

            if confidence > best_conf:
                best_conf      = confidence
                best_name      = face["name"] if confidence >= self.confidence_threshold else "Inconnu"
                best_face_data = face if confidence >= self.confidence_threshold else None

        return best_name, best_conf, best_face_data

    def _announce(self, result: Dict) -> None:
        """Déclenche le callback si la personne n'a pas été annoncée récemment."""
        now  = time.time()
        name = result["name"]
        if (now - self._last_seen.get(name, 0)) >= self.announce_interval:
            self._last_seen[name] = now

            # Mise à jour des stats et historique
            if result.get("face_id"):
                self._update_seen(result["face_id"])

            if self.on_recognized:
                self.on_recognized(name, result["confidence"])

    def _update_seen(self, face_id: int) -> None:
        """Met à jour le compteur et l'historique pour une personne reconnue."""
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.execute("""
                UPDATE known_faces SET
                    times_seen   = times_seen + 1,
                    last_seen_at = CURRENT_TIMESTAMP
                WHERE id = ?
            """, (face_id,))
            conn.execute(
                "INSERT INTO face_history (face_id) VALUES (?)",
                (face_id,)
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.debug(f"_update_seen : {e}")

    # ------------------------------------------------------------------ #
    #  Message d'accueil personnalisé                                       #
    # ------------------------------------------------------------------ #

    def get_greeting(self, result: Dict) -> str:
        """
        Génère le message d'accueil pour une personne reconnue.

        Args:
            result: Résultat de process() pour une personne.

        Returns:
            Message vocal personnalisé.
        """
        name = result["name"]
        if name == "Inconnu":
            return "Personne inconnue détectée."

        # Message personnalisé si défini
        greeting = result.get("greeting", "")
        if greeting:
            return greeting

        # Message basé sur la relation
        relationship = result.get("relationship", "")
        greetings_map = {
            "parent":       f"Bonjour, votre parent {name} est là !",
            "enfant":       f"Votre enfant {name} est devant vous.",
            "conjoint":     f"Bonjour {name} !",
            "frère/sœur":   f"Votre frère ou sœur {name} est là.",
            "ami":          f"Votre ami {name} est là !",
            "collègue":     f"Votre collègue {name} est devant vous.",
            "voisin":       f"Votre voisin {name} est là.",
            "médecin":      f"Le docteur {name} est devant vous.",
            "aidant":       f"Votre aidant {name} est là.",
        }

        return greetings_map.get(relationship, f"Bonjour {name} !")

    # ------------------------------------------------------------------ #
    #  Annotation visuelle                                                  #
    # ------------------------------------------------------------------ #

    def draw_faces(self, frame: np.ndarray, results: List[Dict]) -> np.ndarray:
        """Dessine les rectangles, noms et relations sur l'image."""
        output = frame.copy()
        for res in results:
            x1, y1, x2, y2 = res["bbox"]
            name  = res["name"]
            conf  = res["confidence"]
            known = res["known"]

            # Couleur par groupe
            group = res.get("group", "")
            color_map = {
                "Famille":   (0, 200, 0),      # Vert
                "Amis":      (255, 180, 0),     # Bleu clair
                "Collègues": (200, 150, 0),     # Bleu-vert
                "Voisins":   (100, 200, 200),   # Jaune-vert
            }
            color = color_map.get(group, (0, 200, 0) if known else (0, 100, 255))

            # Rectangle
            thickness = 3 if res.get("favorite") else 2
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

            # Label enrichi
            if known:
                rel = res.get("relationship", "")
                label = f"{name}"
                if rel:
                    label += f" ({rel})"
                label += f" {conf:.0%}"
            else:
                label = "Inconnu"

            # Fond pour le texte
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.55
            (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
            cv2.rectangle(output, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
            cv2.putText(output, label, (x1 + 3, y1 - 5),
                        font, scale, (0, 0, 0), 1, cv2.LINE_AA)

            # Icône favori
            if res.get("favorite"):
                cv2.putText(output, "★", (x2 - 20, y1 + 20),
                            font, 0.6, (0, 255, 255), 2)

        return output

    def list_known_faces(self) -> List[str]:
        """Retourne la liste des noms connus."""
        return [f["name"] for f in self._known_faces]

    @property
    def known_count(self) -> int:
        return len(self._known_faces)


# ================================================================== #
#  Test standalone                                                      #
# ================================================================== #

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    rec = FaceRecognizer()
    print(f"\n{rec.known_count} visage(s) connu(s)")
    print(f"Groupes : {rec.list_groups()}")

    faces = rec.list_faces()
    for f in faces:
        print(f"  [{f['id']}] {f['name']} ({f['group_name']}) "
              f"— vu {f['times_seen']} fois, {f['encoding_count']} encodage(s)")

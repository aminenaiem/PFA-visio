"""
api_server.py — Serveur API REST (FastAPI) pour Vision Assistant Mobile.

Expose tous les modules Python existants comme endpoints REST/WebSocket
pour l'application mobile Flutter.

Endpoints principaux :
  POST /api/detect          — Reçoit une frame, retourne les détections
  POST /api/ocr             — Reçoit une frame, retourne le texte OCR
  POST /api/faces/recognize — Reçoit une frame, retourne les visages
  GET  /api/faces           — Liste les visages connus
  POST /api/faces           — Enregistre un nouveau visage
  PUT  /api/faces/{id}      — Met à jour un visage
  DEL  /api/faces/{id}      — Supprime un visage
  GET  /api/faces/{id}/photo— Récupère la photo
  POST /api/navigation/start— Démarre la navigation
  POST /api/navigation/update—Met à jour position + heading (GPS mobile)
  GET  /api/navigation/status—Status de navigation
  GET  /api/navigation/places—Liste des lieux
  POST /api/navigation/emergency — Alerte d'urgence
  GET  /api/settings        — Préférences utilisateur
  POST /api/settings        — Met à jour les préférences
  GET  /api/stats           — Statistiques d'utilisation
  WS   /api/stream          — Flux temps réel (frames + résultats)

Démarrage :
  python api_server.py
  ou : uvicorn api_server:app --host 0.0.0.0 --port 8000
"""

import os
import sys
import json
import base64
import logging
import time
import io
import asyncio
import threading
import numpy as np
import cv2
from typing import Optional, List

from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Import des modules locaux ─────────────────────────────────────────
from database import init_db, get_preference, set_preference, get_all_preferences
from face_recognition_module import FaceRecognizer
from navigation import NavigationModule
from statistics import StatisticsManager
from direction_reader import DirectionReader

logger = logging.getLogger("api_server")

# ═══════════════════════════════════════════════════════════════════════ #
#  Configuration                                                         #
# ═══════════════════════════════════════════════════════════════════════ #

def load_config(path="config.json") -> dict:
    try:
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

config = load_config()

# ═══════════════════════════════════════════════════════════════════════ #
#  FastAPI App                                                            #
# ═══════════════════════════════════════════════════════════════════════ #

app = FastAPI(
    title="Vision Assistant API",
    description="API REST pour l'application mobile Vision Assistant (aide aux malvoyants)",
    version="2.0.0",
)

# CORS — autorise les connexions depuis le mobile
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ═══════════════════════════════════════════════════════════════════════ #
#  Modules (initialisés au démarrage)                                     #
# ═══════════════════════════════════════════════════════════════════════ #

# Modules globaux (singleton)
face_rec: Optional[FaceRecognizer] = None
nav_module: Optional[NavigationModule] = None
stats_mgr: Optional[StatisticsManager] = None
dir_reader: Optional[DirectionReader] = None
yolo_model = None


@app.on_event("startup")
async def startup_modules():
    """Initialise tous les modules au démarrage du serveur."""
    global face_rec, nav_module, stats_mgr, dir_reader, yolo_model

    init_db()
    logger.info("Initialisation des modules API...")

    # Face recognition
    cfg_face = config.get("face_recognition", {})
    face_rec = FaceRecognizer(
        confidence_threshold=cfg_face.get("confidence_threshold", 0.5),
        announce_interval=cfg_face.get("announce_interval", 5.0),
    )

    # Navigation
    cfg_nav = config.get("navigation", {})
    nav_module = NavigationModule(
        arrival_radius=cfg_nav.get("arrival_radius", 20.0),
        guidance_interval=cfg_nav.get("guidance_interval", 10.0),
    )

    # Statistics
    stats_mgr = StatisticsManager()

    # Direction reader
    dir_reader = DirectionReader()

    # YOLO model
    try:
        from ultralytics import YOLO
        model_name = config.get("detection", {}).get("model", "yolov8n.pt")
        yolo_model = YOLO(model_name)
        logger.info(f"Modèle YOLO chargé : {model_name}")
    except ImportError:
        logger.warning("ultralytics non installé — détection YOLO désactivée")
    except Exception as e:
        logger.error(f"Erreur chargement YOLO : {e}")

    logger.info("=== API Vision Assistant prête ===")


# ═══════════════════════════════════════════════════════════════════════ #
#  Helpers                                                                #
# ═══════════════════════════════════════════════════════════════════════ #

def decode_frame(file_bytes: bytes) -> np.ndarray:
    """Décode une image reçue en bytes (JPEG/PNG) en numpy array BGR."""
    nparr = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Image invalide")
    return frame

def decode_base64_frame(b64_string: str) -> np.ndarray:
    """Décode une image base64 en numpy array BGR."""
    img_bytes = base64.b64decode(b64_string)
    return decode_frame(img_bytes)

# Labels FR pour YOLO COCO
LABELS_FR = {
    "person": "personne", "bicycle": "vélo", "car": "voiture",
    "motorcycle": "moto", "airplane": "avion", "bus": "bus",
    "train": "train", "truck": "camion", "boat": "bateau",
    "traffic light": "feu de circulation", "fire hydrant": "borne incendie",
    "stop sign": "panneau stop", "parking meter": "parcmètre",
    "bench": "banc", "bird": "oiseau", "cat": "chat",
    "dog": "chien", "horse": "cheval", "sheep": "mouton",
    "cow": "vache", "elephant": "éléphant", "bear": "ours",
    "zebra": "zèbre", "giraffe": "girafe", "backpack": "sac à dos",
    "umbrella": "parapluie", "handbag": "sac à main", "tie": "cravate",
    "suitcase": "valise", "frisbee": "frisbee", "skis": "skis",
    "snowboard": "snowboard", "sports ball": "ballon",
    "kite": "cerf-volant", "baseball bat": "batte",
    "baseball glove": "gant de baseball", "skateboard": "skateboard",
    "surfboard": "planche de surf", "tennis racket": "raquette",
    "bottle": "bouteille", "wine glass": "verre à vin", "cup": "tasse",
    "fork": "fourchette", "knife": "couteau", "spoon": "cuillère",
    "bowl": "bol", "banana": "banane", "apple": "pomme",
    "sandwich": "sandwich", "orange": "orange", "broccoli": "brocoli",
    "carrot": "carotte", "hot dog": "hot-dog", "pizza": "pizza",
    "donut": "beignet", "cake": "gâteau", "chair": "chaise",
    "couch": "canapé", "potted plant": "plante", "bed": "lit",
    "dining table": "table", "toilet": "toilettes", "tv": "télévision",
    "laptop": "ordinateur portable", "mouse": "souris",
    "remote": "télécommande", "keyboard": "clavier",
    "cell phone": "téléphone", "microwave": "micro-ondes",
    "oven": "four", "toaster": "grille-pain", "sink": "évier",
    "refrigerator": "réfrigérateur", "book": "livre",
    "clock": "horloge", "vase": "vase", "scissors": "ciseaux",
    "teddy bear": "nounours", "hair drier": "sèche-cheveux",
    "toothbrush": "brosse à dents",
}


# ═══════════════════════════════════════════════════════════════════════ #
#  Pydantic Models                                                        #
# ═══════════════════════════════════════════════════════════════════════ #

class FaceCreateRequest(BaseModel):
    name: str
    relationship: str = ""
    group_name: str = "Autres"
    phone: str = ""
    notes: str = ""
    greeting: str = ""

class FaceUpdateRequest(BaseModel):
    name: Optional[str] = None
    relationship: Optional[str] = None
    group_name: Optional[str] = None
    phone: Optional[str] = None
    notes: Optional[str] = None
    greeting: Optional[str] = None
    favorite: Optional[int] = None

class NavigationStartRequest(BaseModel):
    destination: str

class GPSUpdateRequest(BaseModel):
    latitude: float
    longitude: float
    heading: float = 0.0

class SettingsUpdateRequest(BaseModel):
    key: str
    value: str

class FrameBase64Request(BaseModel):
    image: str   # base64 encoded JPEG


# ═══════════════════════════════════════════════════════════════════════ #
#  API Endpoints : Health                                                 #
# ═══════════════════════════════════════════════════════════════════════ #

@app.get("/")
async def root():
    return {"status": "ok", "service": "Vision Assistant API", "version": "2.0.0"}

@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "modules": {
            "yolo": yolo_model is not None,
            "face_recognition": face_rec is not None,
            "navigation": nav_module is not None,
            "statistics": stats_mgr is not None,
            "direction_reader": dir_reader is not None,
        }
    }


# ═══════════════════════════════════════════════════════════════════════ #
#  API Endpoints : Détection d'objets                                     #
# ═══════════════════════════════════════════════════════════════════════ #

@app.post("/api/detect")
async def detect_objects(file: UploadFile = File(...)):
    """Détecte les objets dans une image uploadée."""
    if not yolo_model:
        raise HTTPException(status_code=503, detail="Modèle YOLO non chargé")

    contents = await file.read()
    frame = decode_frame(contents)
    h, w = frame.shape[:2]

    confidence = float(get_preference("confidence_threshold", "0.5"))
    results = yolo_model(frame, conf=confidence, verbose=False)

    detections = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label_en = result.names.get(cls_id, "unknown")
            label_fr = LABELS_FR.get(label_en, label_en)
            cx = (x1 + x2) // 2
            col = min(int(cx / w * 3), 2)
            zone = ["gauche", "centre", "droite"][col]
            area_ratio = ((x2-x1) * (y2-y1)) / (w * h)

            detections.append({
                "label_en": label_en,
                "label_fr": label_fr,
                "confidence": round(conf, 3),
                "bbox": [x1, y1, x2, y2],
                "zone": zone,
                "area_ratio": round(area_ratio, 4),
            })

    detections.sort(key=lambda d: d["area_ratio"], reverse=True)

    # Log detection
    if detections and stats_mgr:
        stats_mgr.log_detection(detections[0]["label_fr"], detections[0]["zone"])

    # Direction analysis
    direction_instructions = []
    if dir_reader and detections:
        det_for_dir = []
        for d in detections:
            det_for_dir.append({
                **d,
                "bbox": tuple(d["bbox"]),
            })
        instructions = dir_reader.process(det_for_dir, frame_w=w, frame_h=h)
        direction_instructions = [{"text": i["text"], "priority": i["priority"]} for i in instructions]

    return {
        "detections": detections[:10],
        "count": len(detections),
        "frame_size": [w, h],
        "direction_instructions": direction_instructions,
    }

@app.post("/api/detect/base64")
async def detect_objects_base64(request: FrameBase64Request):
    """Détecte les objets dans une image encodée en base64."""
    if not yolo_model:
        raise HTTPException(status_code=503, detail="Modèle YOLO non chargé")

    frame = decode_base64_frame(request.image)
    h, w = frame.shape[:2]

    confidence = float(get_preference("confidence_threshold", "0.5"))
    results = yolo_model(frame, conf=confidence, verbose=False)

    detections = []
    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label_en = result.names.get(cls_id, "unknown")
            label_fr = LABELS_FR.get(label_en, label_en)
            area_ratio = ((x2-x1) * (y2-y1)) / (w * h)
            cx = (x1 + x2) // 2
            col = min(int(cx / w * 3), 2)
            zone = ["gauche", "centre", "droite"][col]

            detections.append({
                "label_en": label_en,
                "label_fr": label_fr,
                "confidence": round(conf, 3),
                "bbox": [x1, y1, x2, y2],
                "zone": zone,
                "area_ratio": round(area_ratio, 4),
            })

    detections.sort(key=lambda d: d["area_ratio"], reverse=True)
    return {"detections": detections[:10], "count": len(detections)}


# ═══════════════════════════════════════════════════════════════════════ #
#  API Endpoints : OCR                                                    #
# ═══════════════════════════════════════════════════════════════════════ #

@app.post("/api/ocr")
async def ocr_image(file: UploadFile = File(...)):
    """Extrait le texte d'une image."""
    try:
        from ocr import OCRReader
        from translation import Translator
    except ImportError as e:
        raise HTTPException(status_code=503, detail=f"Module OCR non disponible : {e}")

    contents = await file.read()
    frame = decode_frame(contents)

    ocr_lang = get_preference("ocr_lang", "fra+eng")
    ocr = OCRReader(lang=ocr_lang)

    if not ocr.is_available:
        raise HTTPException(status_code=503, detail="Tesseract OCR non installé")

    text, confidence = ocr.extract_text(frame)

    result = {
        "text": text or "",
        "confidence": round(confidence, 1),
        "translated": None,
    }

    # Traduction automatique
    if text and len(text.strip()) > 3:
        try:
            target = get_preference("translation_target", "fr")
            source = get_preference("translation_source", "auto")
            translator = Translator(source=source, target=target)
            if translator.is_available:
                translated = translator.translate(text)
                if translated and translated != text:
                    result["translated"] = translated
        except Exception:
            pass

    return result


# ═══════════════════════════════════════════════════════════════════════ #
#  API Endpoints : Reconnaissance faciale                                 #
# ═══════════════════════════════════════════════════════════════════════ #

@app.post("/api/faces/recognize")
async def recognize_faces(file: UploadFile = File(...)):
    """Reconnaît les visages dans une image."""
    contents = await file.read()
    frame = decode_frame(contents)

    results = face_rec.process(frame)

    faces = []
    for r in results:
        faces.append({
            "name": r["name"],
            "confidence": round(r["confidence"], 3),
            "bbox": list(r["bbox"]),
            "known": r["known"],
            "greeting": face_rec.get_greeting(r) if r["known"] else "",
            "relationship": r.get("relationship", ""),
            "group": r.get("group", ""),
            "face_id": r.get("face_id"),
        })

    return {"faces": faces, "count": len(faces)}


@app.get("/api/faces")
async def list_faces(group: Optional[str] = None):
    """Liste tous les visages connus."""
    faces = face_rec.list_faces(group=group)
    return {"faces": faces, "count": len(faces)}


@app.get("/api/faces/groups")
async def list_face_groups():
    """Liste les groupes de contacts."""
    return {"groups": face_rec.list_groups()}


@app.get("/api/faces/{face_id}")
async def get_face_detail(face_id: int):
    """Détail d'un visage."""
    face = face_rec.get_face(face_id)
    if not face:
        raise HTTPException(status_code=404, detail="Visage non trouvé")
    return face


@app.post("/api/faces")
async def create_face(file: UploadFile = File(...),
                      name: str = Form(""),
                      relationship: str = Form(""),
                      group_name: str = Form("Autres"),
                      phone: str = Form(""),
                      notes: str = Form(""),
                      greeting: str = Form("")):
    """Enregistre un nouveau visage avec photo."""
    if not name:
        raise HTTPException(status_code=400, detail="Le nom est requis")

    contents = await file.read()
    frame = decode_frame(contents)

    ok = face_rec.register_face(
        frame, name,
        relationship=relationship,
        group_name=group_name,
        phone=phone,
        notes=notes,
        greeting=greeting,
    )

    if ok:
        return {"status": "ok", "message": f"Visage de {name} enregistré"}
    else:
        raise HTTPException(status_code=400, detail="Aucun visage détecté dans l'image")


@app.put("/api/faces/{face_id}")
async def update_face(face_id: int, request: FaceUpdateRequest):
    """Met à jour les informations d'un visage."""
    updates = {k: v for k, v in request.dict().items() if v is not None}
    if not updates:
        raise HTTPException(status_code=400, detail="Aucun champ à mettre à jour")

    ok = face_rec.update_face(face_id, **updates)
    if ok:
        return {"status": "ok", "message": "Visage mis à jour"}
    raise HTTPException(status_code=404, detail="Visage non trouvé")


@app.delete("/api/faces/{face_id}")
async def delete_face(face_id: int):
    """Supprime un visage."""
    ok = face_rec.delete_face(face_id=face_id)
    if ok:
        return {"status": "ok", "message": "Visage supprimé"}
    raise HTTPException(status_code=404, detail="Visage non trouvé")


@app.post("/api/faces/{face_id}/encoding")
async def add_face_encoding(face_id: int, file: UploadFile = File(...)):
    """Ajoute un encodage supplémentaire pour une personne."""
    contents = await file.read()
    frame = decode_frame(contents)

    ok = face_rec.add_encoding(face_id, frame)
    if ok:
        return {"status": "ok", "message": "Encodage ajouté"}
    raise HTTPException(status_code=400, detail="Visage non détecté ou module non disponible")


@app.get("/api/faces/{face_id}/photo")
async def get_face_photo(face_id: int):
    """Retourne la photo d'un visage."""
    face = face_rec.get_face(face_id)
    if not face or not face.get("encodings"):
        raise HTTPException(status_code=404, detail="Photo non trouvée")

    # Première photo disponible
    for enc in face["encodings"]:
        path = enc.get("image_path", "")
        if path and os.path.isfile(path):
            return FileResponse(path, media_type="image/jpeg")

    raise HTTPException(status_code=404, detail="Fichier image non trouvé")


@app.get("/api/faces/search/{query}")
async def search_faces(query: str):
    """Recherche dans les visages connus."""
    results = face_rec.search_faces(query)
    return {"results": results, "count": len(results)}


@app.get("/api/faces/history")
async def get_face_history(face_id: Optional[int] = None, limit: int = 50):
    """Historique des interactions."""
    history = face_rec.get_history(face_id=face_id, limit=limit)
    return {"history": history}


@app.post("/api/faces/export")
async def export_faces():
    """Exporte la base de visages."""
    path = face_rec.export_database()
    return FileResponse(path, media_type="application/json", filename="faces_export.json")


# ═══════════════════════════════════════════════════════════════════════ #
#  API Endpoints : Navigation                                             #
# ═══════════════════════════════════════════════════════════════════════ #

@app.post("/api/navigation/start")
async def nav_start(request: NavigationStartRequest):
    """Démarre la navigation vers une destination."""
    msg = nav_module.set_destination_by_name(request.destination)
    return {"status": "ok", "message": msg, "navigating": nav_module.is_navigating}


@app.post("/api/navigation/stop")
async def nav_stop():
    """Arrête la navigation."""
    nav_module._active = False
    return {"status": "ok", "message": "Navigation arrêtée"}


@app.post("/api/navigation/update")
async def nav_update(request: GPSUpdateRequest):
    """Met à jour la position GPS depuis le mobile."""
    instruction = nav_module.update_from_mobile(
        request.latitude, request.longitude, request.heading
    )
    return {
        "status": "ok",
        "instruction": instruction,
        "navigating": nav_module.is_navigating,
        "distance": nav_module._current.distance_to(nav_module._destination)
            if nav_module._destination and nav_module._current else None,
    }


@app.get("/api/navigation/status")
async def nav_status():
    """Status de la navigation."""
    pos = nav_module.current_position
    return {
        "navigating": nav_module.is_navigating,
        "status_text": nav_module.get_status(),
        "position": {"lat": pos.lat, "lon": pos.lon} if pos else None,
        "gps_source": nav_module._gps_source,
    }


@app.get("/api/navigation/places")
async def nav_places():
    """Liste des lieux disponibles."""
    places = nav_module.list_places()
    return {"places": places}


@app.post("/api/navigation/save")
async def nav_save_place(name: str = "Ma position"):
    """Sauvegarde la position actuelle."""
    msg = nav_module.save_current_as(name)
    return {"status": "ok", "message": msg}


@app.post("/api/navigation/emergency")
async def nav_emergency():
    """Alerte d'urgence."""
    msg = nav_module.emergency_alert()
    return {"status": "emergency", "message": msg}


# ═══════════════════════════════════════════════════════════════════════ #
#  API Endpoints : Paramètres                                             #
# ═══════════════════════════════════════════════════════════════════════ #

@app.get("/api/settings")
async def get_settings():
    """Retourne toutes les préférences."""
    return {"settings": get_all_preferences()}


@app.post("/api/settings")
async def update_settings(request: SettingsUpdateRequest):
    """Met à jour une préférence."""
    ok = set_preference(request.key, request.value)
    if ok:
        return {"status": "ok", "key": request.key, "value": request.value}
    raise HTTPException(status_code=500, detail="Erreur mise à jour")


# ═══════════════════════════════════════════════════════════════════════ #
#  API Endpoints : Statistiques                                           #
# ═══════════════════════════════════════════════════════════════════════ #

@app.get("/api/stats")
async def get_stats():
    """Statistiques d'utilisation."""
    return {
        "summary": stats_mgr.get_usage_summary(),
        "top_objects": stats_mgr.get_top_objects(days=7),
        "peak_hours": stats_mgr.get_peak_hours(),
        "suggestions": stats_mgr.get_suggestions(),
    }


# ═══════════════════════════════════════════════════════════════════════ #
#  WebSocket : Flux temps réel                                            #
# ═══════════════════════════════════════════════════════════════════════ #

@app.websocket("/api/stream")
async def stream_websocket(websocket: WebSocket):
    """
    WebSocket pour le flux temps réel.

    Le client envoie des frames JPEG en base64.
    Le serveur répond avec les détections, OCR, visages.
    """
    await websocket.accept()
    logger.info("WebSocket client connecté")

    try:
        while True:
            data = await websocket.receive_json()
            action = data.get("action", "detect")

            if "image" not in data:
                await websocket.send_json({"error": "Image manquante"})
                continue

            try:
                frame = decode_base64_frame(data["image"])
            except Exception:
                await websocket.send_json({"error": "Image invalide"})
                continue

            h, w = frame.shape[:2]
            response = {"action": action, "timestamp": time.time()}

            if action == "detect" and yolo_model:
                confidence = float(get_preference("confidence_threshold", "0.5"))
                results = yolo_model(frame, conf=confidence, verbose=False)
                detections = []
                for result in results:
                    if result.boxes is None:
                        continue
                    for box in result.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        cls_id = int(box.cls[0])
                        label_en = result.names.get(cls_id, "unknown")
                        detections.append({
                            "label_fr": LABELS_FR.get(label_en, label_en),
                            "confidence": round(float(box.conf[0]), 3),
                            "bbox": [x1, y1, x2, y2],
                            "area_ratio": round(((x2-x1)*(y2-y1))/(w*h), 4),
                        })
                response["detections"] = detections[:10]

            elif action == "faces":
                face_results = face_rec.process(frame)
                response["faces"] = [{
                    "name": r["name"],
                    "confidence": round(r["confidence"], 3),
                    "bbox": list(r["bbox"]),
                    "known": r["known"],
                    "greeting": face_rec.get_greeting(r) if r["known"] else "",
                } for r in face_results]

            elif action == "full":
                # Détection + visages
                if yolo_model:
                    confidence = float(get_preference("confidence_threshold", "0.5"))
                    results = yolo_model(frame, conf=confidence, verbose=False)
                    detections = []
                    for result in results:
                        if result.boxes is None:
                            continue
                        for box in result.boxes:
                            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                            cls_id = int(box.cls[0])
                            label_en = result.names.get(cls_id, "unknown")
                            detections.append({
                                "label_fr": LABELS_FR.get(label_en, label_en),
                                "confidence": round(float(box.conf[0]), 3),
                                "bbox": [x1, y1, x2, y2],
                                "area_ratio": round(((x2-x1)*(y2-y1))/(w*h), 4),
                            })
                    response["detections"] = detections[:10]

                face_results = face_rec.process(frame)
                response["faces"] = [{
                    "name": r["name"],
                    "bbox": list(r["bbox"]),
                    "known": r["known"],
                } for r in face_results]

            await websocket.send_json(response)

    except WebSocketDisconnect:
        logger.info("WebSocket client déconnecté")
    except Exception as e:
        logger.error(f"WebSocket erreur : {e}")


# ═══════════════════════════════════════════════════════════════════════ #
#  Main                                                                   #
# ═══════════════════════════════════════════════════════════════════════ #

if __name__ == "__main__":
    import uvicorn

    LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s : %(message)s"
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)

    host = config.get("api_server", {}).get("host", "0.0.0.0")
    port = config.get("api_server", {}).get("port", 8000)

    print(f"\n{'═'*62}")
    print(f"  👁  Vision Assistant API Server")
    print(f"  Écoute sur http://{host}:{port}")
    print(f"  Documentation : http://{host}:{port}/docs")
    print(f"{'═'*62}\n")

    uvicorn.run(app, host=host, port=port, log_level="info")

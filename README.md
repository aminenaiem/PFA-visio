# 👁 Vision Assistant — Aide aux malvoyants

Application Python complète d'assistance en temps réel pour les personnes malvoyantes.
Fonctionne sur PC Windows/Linux avec une webcam intégrée.

---

## 🚀 Fonctionnalités

| Module | Fonctionnalité |
|--------|---------------|
| 🎯 **Détection** | YOLOv8 nano — 80 classes d'objets en temps réel |
| 📢 **Narration** | Descriptions vocales enrichies (9 zones, distance, mouvement) |
| 📖 **OCR** | Lecture de texte via Tesseract (français + anglais) |
| 🌍 **Traduction** | Google Translate sans clé API |
| 🔊 **TTS** | Synthèse vocale via PowerShell SAPI (Windows natif) |
| 🎤 **Commandes vocales** | Contrôle vocal de l'app ("Lire texte", "Aller à Pharmacie") |
| 🔈 **Audio** | Détection de sons forts (klaxon, alarme) via microphone |
| 👤 **Visages** | Reconnaissance faciale locale (base SQLite privée) |
| 🗺 **Navigation** | GPS simulé avec indications vocales de direction |
| 📊 **Statistiques** | Historique, suggestions personnalisées |
| 🚨 **Urgence** | Bouton d'urgence avec position simulée |
| 🖥 **GUI** | Interface Tkinter avec journal en temps réel |

---

## 📦 Installation

### Étape 1 — Python 3.9+
```bash
python --version   # Doit être 3.9 ou supérieur
```

### Étape 2 — Tesseract OCR (obligatoire)
**Windows :**
```
https://github.com/UB-Mannheim/tesseract/wiki
→ Télécharger tesseract-ocr-w64-setup-5.x.x.exe
→ Cocher "French" et "English" lors de l'installation
```
**Linux :**
```bash
sudo apt install tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng
```

### Étape 3 — Dépendances Python (étape par étape)
```bash
# Essentiels
pip install opencv-python numpy Pillow ultralytics pytesseract deep-translator pyttsx3

# Audio et détection de sons
pip install sounddevice

# Commandes vocales
pip install SpeechRecognition
# Windows seulement (microphone) :
pip install pipwin
pipwin install pyaudio
# Linux seulement :
sudo apt install portaudio19-dev && pip install pyaudio

# Reconnaissance faciale haute précision (optionnel)
# Linux/Mac :
pip install face-recognition
# Windows : voir section ci-dessous
```

### Reconnaissance faciale sur Windows (optionnel)
```bash
# Option simple (CMake + Visual Studio Build Tools requis) :
pip install cmake
pip install dlib
pip install face-recognition

# Alternative sans compilation : mode Haar Cascade automatique
# (détection seule, sans identification — aucune installation requise)
```

---

## ▶ Lancement

```bash
cd vision_assistant
python main.py
```

### Options
```bash
python main.py --no-gui          # Mode console seulement
python main.py --camera 1        # Caméra secondaire
python main.py --lang en         # Langue TTS anglais
python main.py --list-voices     # Lister les voix disponibles
python main.py --stats           # Afficher les statistiques
python main.py --navigate-to Pharmacie   # Démarrer navigation
python main.py --reset-prefs     # Réinitialiser les préférences
```

---

## ⌨ Raccourcis clavier

| Touche | Action |
|--------|--------|
| `q` / Échap | Quitter |
| `ESPACE` | OCR immédiat |
| `d` | Décrire la scène complète (voix lente) |
| `v` | Tester les 3 niveaux de voix |
| `+` | Accélérer la voix |
| `-` | Ralentir la voix |
| `r` | Réinitialiser le narrateur |
| `o` | OCR on/off |
| `t` | Traduction on/off |
| `g` | Guidage on/off |
| `s` | Sauvegarder la frame |
| `f` | Enregistrer le visage visible |
| `F` | Reconnaissance faciale on/off |
| `n` | Statut de la navigation |
| `e` | BOUTON D'URGENCE |
| `p` | Afficher une suggestion |
| `TAB` | Commandes vocales on/off |

---

## 🎤 Commandes vocales (après TAB)

| Commande | Action |
|----------|--------|
| "Lire texte" | Lance OCR immédiat |
| "Décrire scène" | Description complète |
| "Activer/Désactiver traduction" | Toggle traduction |
| "Activer/Désactiver guidage" | Toggle guidage |
| "Urgence" | Bouton d'urgence |
| "Aller à Pharmacie" | Navigation vers un lieu |
| "Sauvegarder position" | Sauvegarde lieu actuel |
| "Plus rapide / Plus lent" | Vitesse TTS |
| "Statut" | État de tous les modules |
| "Lieux disponibles" | Liste des destinations |
| "Arrêter" | Quitte l'application |

---

## 🗂 Structure du projet

```
vision_assistant/
│
├── main.py                  # Point d'entrée — orchestration complète
├── vision.py                # Webcam + détection YOLOv8
├── narrator.py              # Narration vocale enrichie (9 zones, distance, mouvement)
├── ocr.py                   # Lecture de texte (Tesseract)
├── translation.py           # Traduction (deep-translator)
├── tts.py                   # Synthèse vocale (PowerShell SAPI / espeak / pyttsx3)
├── audio.py                 # Détection de sons (sounddevice)
├── face_recognition_module.py  # Reconnaissance faciale (OpenCV Haar / face-recognition)
├── navigation.py            # Navigation GPS simulée
├── voice_commands.py        # Commandes vocales (SpeechRecognition)
├── statistics.py            # Statistiques et suggestions
├── database.py              # Préférences SQLite
├── gui.py                   # Interface Tkinter
├── config.json              # Configuration centralisée
├── requirements.txt         # Dépendances Python
└── README.md                # Ce fichier
```

---

## ⚙ Configuration (config.json)

```json
{
  "tts": {
    "rate": 0,        // Vitesse SAPI : -10 (lent) à +10 (rapide)
    "volume": 1.0     // Volume : 0.0 à 1.0
  },
  "detection": {
    "confidence_threshold": 0.5,   // Seuil YOLOv8 (0–1)
    "announce_interval": 4.0       // Délai entre annonces (secondes)
  },
  "audio": {
    "enabled": true,
    "loud_threshold": 0.35         // Seuil détection son fort
  },
  "face_recognition": {
    "enabled": false               // Activer manuellement avec F
  },
  "voice_commands": {
    "enabled": true,
    "language": "fr-FR"           // Langue de reconnaissance vocale
  }
}
```

---

## 🏗 Architecture technique

```
Webcam
  ↓
vision.py (YOLOv8)
  ↓
narrator.py ──────────────────→ tts.py (PowerShell SAPI)
  ↓                                 ↑
ocr.py → translation.py ────────────┤
  ↓                                 │
audio.py ──────────────────────────→┤
  ↓                                 │
face_recognition_module.py ─────────┤
  ↓                                 │
navigation.py ──────────────────────┤
  ↓                                 │
voice_commands.py ──────────────────┤
  ↓                                 │
statistics.py                        │
  ↓                                 │
database.py (SQLite)                 │
  ↓                                 │
gui.py (Tkinter) ←──────────────────┘
  ↓
main.py (orchestration)
```

---

## 🔒 Confidentialité

- **Aucune donnée** envoyée sans autorisation
- Traduction : requêtes HTTP anonymes vers Google Translate
- YOLO, OCR, TTS, navigation : 100% hors ligne
- Visages : stockés uniquement en local (`faces.db`)
- Préférences : stockées en local (`vision_assistant.db`)

---

## 🐛 Dépannage

**"Caméra non disponible"**
```bash
python main.py --camera 1   # Essayez l'index 1 ou 2
```

**"Tesseract introuvable"**
```
Ajoutez au PATH Windows : C:\Program Files\Tesseract-OCR
```

**"Pas de son"**
```bash
python tts.py   # Testez le TTS seul, tapez 't' pour tester les 3 niveaux
```

**"sounddevice échoué"**
```bash
# Linux :
sudo apt install libportaudio2
pip install sounddevice
```

**"face-recognition échoué sur Windows"**
```
→ Utilisez le mode Haar Cascade (automatique, sans installation)
→ La détection fonctionne, seule l'identification est moins précise
```

---

## 📄 Licence

Projet éducatif open-source. Code libre de réutilisation avec attribution.

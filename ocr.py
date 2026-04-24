"""
ocr.py — Reconnaissance de texte (OCR) via Tesseract.

Ce module extrait le texte visible dans une image et peut optionnellement
le sauvegarder dans un fichier texte.

Dépendances :
    - pytesseract (pip install pytesseract)
    - Tesseract OCR (https://github.com/UB-Mannheim/tesseract/wiki)
    - opencv-python
    - Pillow
"""

import cv2
import numpy as np
import logging
import os
import time
from datetime import datetime
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

# Vérifie la disponibilité de pytesseract
try:
    import pytesseract
    from PIL import Image

    # Chemin Tesseract sur Windows (adapter si nécessaire)
    tesseract_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
        "/usr/local/bin/tesseract",
    ]
    for path in tesseract_paths:
        if os.path.isfile(path):
            pytesseract.pytesseract.tesseract_cmd = path
            break

    TESSERACT_AVAILABLE = True
    logger.info("Tesseract OCR détecté.")
except ImportError:
    TESSERACT_AVAILABLE = False
    logger.warning("pytesseract non installé. OCR désactivé.")


class OCRReader:
    """
    Lecteur OCR basé sur Tesseract.

    Fournit l'extraction de texte depuis des images OpenCV,
    avec pré-traitement pour améliorer la reconnaissance.
    """

    def __init__(self, lang: str = "fra+eng",
                 min_confidence: int = 60,
                 save_to_file: bool = False,
                 output_file: str = "ocr_output.txt"):
        """
        Initialise le lecteur OCR.

        Args:
            lang:           Langue(s) Tesseract (ex. 'fra+eng', 'fra', 'eng').
            min_confidence: Seuil de confiance minimum (0–100).
            save_to_file:   Si True, sauvegarde les textes dans un fichier.
            output_file:    Chemin du fichier de sortie OCR.
        """
        self.lang           = lang
        self.min_confidence = min_confidence
        self.save_to_file   = save_to_file
        self.output_file    = output_file
        self.available      = TESSERACT_AVAILABLE

        self._last_text     = ""       # Dernier texte extrait
        self._last_time     = 0.0      # Timestamp dernière extraction

    # ------------------------------------------------------------------ #
    #  Pré-traitement d'image                                               #
    # ------------------------------------------------------------------ #

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Pré-traite l'image pour améliorer la reconnaissance OCR.

        Étapes : conversion niveaux de gris → débruitage → binarisation.

        Args:
            frame: Image BGR OpenCV.

        Returns:
            Image binaire améliorée pour Tesseract.
        """
        # Conversion en niveaux de gris
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Mise à l'échelle ×2 pour les petits textes
        h, w = gray.shape
        if w < 800:
            gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)

        # Débruitage
        denoised = cv2.fastNlMeansDenoising(gray, h=10)

        # Binarisation adaptative (meilleure sur fonds variés)
        binary = cv2.adaptiveThreshold(
            denoised, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,
            C=2
        )

        # Dilatation légère pour épaissir les lettres fines
        kernel = np.ones((1, 1), np.uint8)
        processed = cv2.dilate(binary, kernel, iterations=1)

        return processed

    # ------------------------------------------------------------------ #
    #  Extraction de texte                                                  #
    # ------------------------------------------------------------------ #

    def extract_text(self, frame: np.ndarray,
                     preprocess: bool = True) -> Tuple[str, float]:
        """
        Extrait le texte d'une image.

        Args:
            frame:      Image BGR OpenCV.
            preprocess: Si True, applique le pré-traitement.

        Returns:
            Tuple (texte_extrait, confiance_moyenne).
            Retourne ("", 0.0) si aucun texte détecté ou si OCR indisponible.
        """
        if not self.available:
            return "", 0.0

        try:
            # Pré-traitement
            img = self._preprocess(frame) if preprocess else frame
            pil_img = Image.fromarray(img)

            # Configuration Tesseract
            config = (
                "--oem 3 "          # OCR Engine Mode 3 (LSTM)
                "--psm 6 "          # Page Segmentation Mode 6 (bloc de texte)
                "-l " + self.lang
            )

            # Extraction avec données de confiance
            data = pytesseract.image_to_data(
                pil_img,
                config=config,
                output_type=pytesseract.Output.DICT
            )

            # Reconstruction du texte avec filtre de confiance
            words       = []
            confidences = []

            for i, word in enumerate(data["text"]):
                conf = int(data["conf"][i])
                if conf >= self.min_confidence and word.strip():
                    words.append(word)
                    confidences.append(conf)

            text = " ".join(words).strip()
            avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

            if text:
                logger.info(
                    f"OCR : '{text[:80]}...' "
                    f"(confiance : {avg_conf:.1f}%)" if len(text) > 80
                    else f"OCR : '{text}' (confiance : {avg_conf:.1f}%)"
                )
                self._last_text = text
                self._last_time = time.time()

                if self.save_to_file and text != self._last_text:
                    self._save_text(text)

            return text, avg_conf

        except Exception as e:
            logger.error(f"Erreur OCR : {e}")
            return "", 0.0

    def extract_text_simple(self, frame: np.ndarray) -> str:
        """
        Version simplifiée : retourne uniquement le texte (sans confiance).

        Args:
            frame: Image BGR OpenCV.

        Returns:
            Texte extrait sous forme de chaîne.
        """
        text, _ = self.extract_text(frame)
        return text

    # ------------------------------------------------------------------ #
    #  Sauvegarde fichier                                                   #
    # ------------------------------------------------------------------ #

    def _save_text(self, text: str) -> None:
        """
        Sauvegarde le texte extrait dans un fichier avec horodatage.

        Args:
            text: Texte à sauvegarder.
        """
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(self.output_file, "a", encoding="utf-8") as f:
                f.write(f"\n--- {timestamp} ---\n{text}\n")
            logger.info(f"Texte sauvegardé dans '{self.output_file}'")
        except IOError as e:
            logger.error(f"Erreur sauvegarde OCR : {e}")

    # ------------------------------------------------------------------ #
    #  Dessin des annotations sur l'image                                  #
    # ------------------------------------------------------------------ #

    def draw_text_boxes(self, frame: np.ndarray,
                        color: Tuple = (0, 255, 0)) -> np.ndarray:
        """
        Dessine des rectangles autour des mots détectés.

        Args:
            frame: Image BGR originale.
            color: Couleur BGR des rectangles.

        Returns:
            Image annotée.
        """
        if not self.available:
            return frame

        try:
            img = self._preprocess(frame)
            pil_img = Image.fromarray(img)

            config = f"--oem 3 --psm 6 -l {self.lang}"
            data = pytesseract.image_to_data(
                pil_img,
                config=config,
                output_type=pytesseract.Output.DICT
            )

            output = frame.copy()
            scale = frame.shape[1] / img.shape[1]  # Facteur mise à l'échelle

            for i in range(len(data["text"])):
                conf = int(data["conf"][i])
                if conf >= self.min_confidence and data["text"][i].strip():
                    x = int(data["left"][i]   * scale)
                    y = int(data["top"][i]    * scale)
                    w = int(data["width"][i]  * scale)
                    h = int(data["height"][i] * scale)
                    cv2.rectangle(output, (x, y), (x + w, y + h), color, 1)

            return output
        except Exception as e:
            logger.debug(f"draw_text_boxes : {e}")
            return frame

    # ------------------------------------------------------------------ #
    #  Utilitaires                                                          #
    # ------------------------------------------------------------------ #

    def has_text_changed(self, new_text: str, threshold: float = 0.7) -> bool:
        """
        Indique si le nouveau texte est significativement différent du dernier.

        Evite les annonces vocales répétées du même texte.

        Args:
            new_text:  Nouveau texte extrait.
            threshold: Seuil de similarité (0.7 = 70% de ressemblance).

        Returns:
            True si le texte a changé de manière significative.
        """
        if not self._last_text:
            return bool(new_text)
        if not new_text:
            return False

        # Similarité simple basée sur les mots communs
        old_words = set(self._last_text.lower().split())
        new_words = set(new_text.lower().split())

        if not old_words or not new_words:
            return True

        intersection = old_words & new_words
        similarity   = len(intersection) / max(len(old_words), len(new_words))
        return similarity < threshold

    @property
    def last_text(self) -> str:
        """Retourne le dernier texte extrait."""
        return self._last_text

    @property
    def is_available(self) -> bool:
        """Retourne True si Tesseract est disponible."""
        return self.available


# ------------------------------------------------------------------ #
#  Test standalone                                                      #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    ocr = OCRReader(lang="fra+eng")

    if not ocr.is_available:
        print("Tesseract non disponible. Installez-le depuis :")
        print("  https://github.com/UB-Mannheim/tesseract/wiki")
    else:
        # Test avec webcam
        cap = cv2.VideoCapture(0)
        print("Appuyez sur 'q' pour quitter, 'c' pour capturer.")
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.imshow("OCR Test", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif key == ord('c'):
                text, conf = ocr.extract_text(frame)
                print(f"Texte : {text}")
                print(f"Confiance : {conf:.1f}%")

        cap.release()
        cv2.destroyAllWindows()

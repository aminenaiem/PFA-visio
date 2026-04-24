"""
gui.py — Interface graphique Tkinter pour Vision Assistant.

Fournit une fenêtre de contrôle avec :
  - Boutons d'activation/désactivation (OCR, Traduction, Guidage).
  - Paramètres TTS (langue, vitesse).
  - Journal des événements en temps réel.
  - Affichage du flux vidéo intégré (optionnel).
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import logging
import threading
import time
from typing import Optional, Callable

logger = logging.getLogger(__name__)


class AssistantGUI:
    """
    Interface graphique principale de Vision Assistant.

    Utilise Tkinter pour une interface légère, compatible Windows/Linux.
    Les mises à jour se font via des callbacks thread-safe.
    """

    def __init__(self,
                 on_toggle_ocr:         Optional[Callable] = None,
                 on_toggle_translation: Optional[Callable] = None,
                 on_toggle_guidance:    Optional[Callable] = None,
                 on_change_lang:        Optional[Callable] = None,
                 on_change_rate:        Optional[Callable] = None,
                 on_quit:               Optional[Callable] = None):
        """
        Initialise la fenêtre GUI.

        Args:
            on_toggle_ocr:         Callback quand OCR est activé/désactivé.
            on_toggle_translation: Callback pour la traduction.
            on_toggle_guidance:    Callback pour le guidage vocal.
            on_change_lang:        Callback lors du changement de langue.
            on_change_rate:        Callback lors du changement de vitesse TTS.
            on_quit:               Callback lors de la fermeture.
        """
        self.on_toggle_ocr         = on_toggle_ocr
        self.on_toggle_translation = on_toggle_translation
        self.on_toggle_guidance    = on_toggle_guidance
        self.on_change_lang        = on_change_lang
        self.on_change_rate        = on_change_rate
        self.on_quit               = on_quit

        # Fenêtre principale — DOIT être créée avant tout tk.Variable
        self.root = tk.Tk()
        self.root.title("🔎 Vision Assistant — Aide aux malvoyants")
        self.root.geometry("700x600")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Variables d'état (créées après root, sinon RuntimeError)
        self._ocr_enabled         = tk.BooleanVar(master=self.root, value=True)
        self._translation_enabled = tk.BooleanVar(master=self.root, value=True)
        self._guidance_enabled    = tk.BooleanVar(master=self.root, value=True)
        self._lang_var            = tk.StringVar(master=self.root, value="fr")
        self._rate_var            = tk.IntVar(master=self.root, value=150)

        self._build_ui()
        self._log("Vision Assistant démarré. Bienvenue !", "SUCCESS")

    # ------------------------------------------------------------------ #
    #  Construction de l'interface                                          #
    # ------------------------------------------------------------------ #

    def _build_ui(self) -> None:
        """Construit tous les widgets de l'interface."""
        # Styles
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Toggle.TButton",
                         font=("Segoe UI", 11, "bold"),
                         padding=8)
        style.configure("Quit.TButton",
                         font=("Segoe UI", 11, "bold"),
                         padding=8,
                         foreground="red")

        # ── Titre ──────────────────────────────────────────────────────
        title_frame = tk.Frame(self.root, bg="#1e1e2e")
        title_frame.pack(fill="x", padx=10, pady=(10, 0))

        tk.Label(
            title_frame,
            text="👁  Vision Assistant",
            font=("Segoe UI", 18, "bold"),
            fg="#cdd6f4", bg="#1e1e2e"
        ).pack(side="left")

        self._status_label = tk.Label(
            title_frame,
            text="● En cours",
            font=("Segoe UI", 11),
            fg="#a6e3a1", bg="#1e1e2e"
        )
        self._status_label.pack(side="right", padx=10)

        ttk.Separator(self.root, orient="horizontal").pack(fill="x", padx=10, pady=5)

        # ── Contrôles principaux ────────────────────────────────────────
        controls = tk.LabelFrame(
            self.root, text=" Contrôles ",
            font=("Segoe UI", 10, "bold"),
            fg="#89b4fa", bg="#181825",
            padx=10, pady=10
        )
        controls.pack(fill="x", padx=10, pady=5)

        btn_row = tk.Frame(controls, bg="#181825")
        btn_row.pack(fill="x")

        # Bouton OCR
        self._btn_ocr = tk.Button(
            btn_row,
            text="📷  OCR  ON",
            command=self._toggle_ocr,
            bg="#45475a", fg="#cdd6f4",
            activebackground="#585b70",
            font=("Segoe UI", 10, "bold"),
            relief="flat", padx=15, pady=8,
            cursor="hand2"
        )
        self._btn_ocr.pack(side="left", padx=5)

        # Bouton Traduction
        self._btn_trans = tk.Button(
            btn_row,
            text="🌐  Traduction  ON",
            command=self._toggle_translation,
            bg="#45475a", fg="#cdd6f4",
            activebackground="#585b70",
            font=("Segoe UI", 10, "bold"),
            relief="flat", padx=15, pady=8,
            cursor="hand2"
        )
        self._btn_trans.pack(side="left", padx=5)

        # Bouton Guidage
        self._btn_guidance = tk.Button(
            btn_row,
            text="🧭  Guidage  ON",
            command=self._toggle_guidance,
            bg="#45475a", fg="#cdd6f4",
            activebackground="#585b70",
            font=("Segoe UI", 10, "bold"),
            relief="flat", padx=15, pady=8,
            cursor="hand2"
        )
        self._btn_guidance.pack(side="left", padx=5)

        # ── Paramètres TTS ──────────────────────────────────────────────
        settings = tk.LabelFrame(
            self.root, text=" Paramètres vocaux ",
            font=("Segoe UI", 10, "bold"),
            fg="#89b4fa", bg="#181825",
            padx=10, pady=8
        )
        settings.pack(fill="x", padx=10, pady=5)

        settings_row = tk.Frame(settings, bg="#181825")
        settings_row.pack(fill="x")

        # Langue TTS
        tk.Label(settings_row, text="Langue :",
                 fg="#cdd6f4", bg="#181825",
                 font=("Segoe UI", 10)).pack(side="left")

        lang_options = ["fr", "en", "ar", "es", "de", "it", "pt"]
        lang_menu = ttk.Combobox(
            settings_row,
            textvariable=self._lang_var,
            values=lang_options,
            width=6, state="readonly"
        )
        lang_menu.pack(side="left", padx=(4, 20))
        lang_menu.bind("<<ComboboxSelected>>", self._on_lang_change)

        # Vitesse TTS
        tk.Label(settings_row, text="Vitesse :",
                 fg="#cdd6f4", bg="#181825",
                 font=("Segoe UI", 10)).pack(side="left")

        self._rate_scale = tk.Scale(
            settings_row,
            from_=80, to=280,
            orient="horizontal",
            variable=self._rate_var,
            command=self._on_rate_change,
            bg="#181825", fg="#cdd6f4",
            highlightthickness=0,
            troughcolor="#45475a",
            activebackground="#89b4fa",
            length=150
        )
        self._rate_scale.pack(side="left", padx=4)

        self._rate_label = tk.Label(
            settings_row,
            text="150 mots/min",
            fg="#a6e3a1", bg="#181825",
            font=("Segoe UI", 9)
        )
        self._rate_label.pack(side="left", padx=5)

        # ── Stats en temps réel ─────────────────────────────────────────
        stats_frame = tk.Frame(self.root, bg="#1e1e2e")
        stats_frame.pack(fill="x", padx=10, pady=3)

        self._stat_fps = tk.Label(
            stats_frame, text="FPS: --",
            fg="#89dceb", bg="#1e1e2e",
            font=("Consolas", 10)
        )
        self._stat_fps.pack(side="left", padx=10)

        self._stat_objects = tk.Label(
            stats_frame, text="Objets: --",
            fg="#f9e2af", bg="#1e1e2e",
            font=("Consolas", 10)
        )
        self._stat_objects.pack(side="left", padx=10)

        self._stat_ocr = tk.Label(
            stats_frame, text="OCR: --",
            fg="#cba6f7", bg="#1e1e2e",
            font=("Consolas", 10)
        )
        self._stat_ocr.pack(side="left", padx=10)

        # ── Journal des événements ──────────────────────────────────────
        log_frame = tk.LabelFrame(
            self.root, text=" Journal des événements ",
            font=("Segoe UI", 10, "bold"),
            fg="#89b4fa", bg="#181825",
            padx=5, pady=5
        )
        log_frame.pack(fill="both", expand=True, padx=10, pady=5)

        self._log_area = scrolledtext.ScrolledText(
            log_frame,
            height=15,
            font=("Consolas", 9),
            bg="#11111b", fg="#cdd6f4",
            insertbackground="white",
            state="disabled",
            wrap="word",
            relief="flat"
        )
        self._log_area.pack(fill="both", expand=True)

        # Tags de couleur pour le journal
        self._log_area.tag_config("DETECTION", foreground="#f9e2af")
        self._log_area.tag_config("OCR",       foreground="#cba6f7")
        self._log_area.tag_config("TRANSLATE",  foreground="#89dceb")
        self._log_area.tag_config("TTS",        foreground="#a6e3a1")
        self._log_area.tag_config("ERROR",      foreground="#f38ba8")
        self._log_area.tag_config("SUCCESS",    foreground="#a6e3a1")
        self._log_area.tag_config("INFO",       foreground="#89b4fa")

        # ── Bouton Quitter ──────────────────────────────────────────────
        tk.Button(
            self.root,
            text="⏻  Quitter",
            command=self._on_close,
            bg="#313244", fg="#f38ba8",
            activebackground="#45475a",
            font=("Segoe UI", 11, "bold"),
            relief="flat", padx=20, pady=6,
            cursor="hand2"
        ).pack(pady=8)

    # ------------------------------------------------------------------ #
    #  Callbacks boutons                                                    #
    # ------------------------------------------------------------------ #

    def _toggle_ocr(self) -> None:
        """Bascule l'état de l'OCR."""
        state = not self._ocr_enabled.get()
        self._ocr_enabled.set(state)
        if state:
            self._btn_ocr.config(text="📷  OCR  ON",  bg="#45475a")
            self._log("OCR activé.", "SUCCESS")
        else:
            self._btn_ocr.config(text="📷  OCR  OFF", bg="#313244")
            self._log("OCR désactivé.", "INFO")
        if self.on_toggle_ocr:
            self.on_toggle_ocr(state)

    def _toggle_translation(self) -> None:
        """Bascule l'état de la traduction."""
        state = not self._translation_enabled.get()
        self._translation_enabled.set(state)
        if state:
            self._btn_trans.config(text="🌐  Traduction  ON",  bg="#45475a")
            self._log("Traduction activée.", "SUCCESS")
        else:
            self._btn_trans.config(text="🌐  Traduction  OFF", bg="#313244")
            self._log("Traduction désactivée.", "INFO")
        if self.on_toggle_translation:
            self.on_toggle_translation(state)

    def _toggle_guidance(self) -> None:
        """Bascule l'état du guidage vocal."""
        state = not self._guidance_enabled.get()
        self._guidance_enabled.set(state)
        if state:
            self._btn_guidance.config(text="🧭  Guidage  ON",  bg="#45475a")
            self._log("Guidage vocal activé.", "SUCCESS")
        else:
            self._btn_guidance.config(text="🧭  Guidage  OFF", bg="#313244")
            self._log("Guidage vocal désactivé.", "INFO")
        if self.on_toggle_guidance:
            self.on_toggle_guidance(state)

    def _on_lang_change(self, event=None) -> None:
        """Appelé lors du changement de langue."""
        lang = self._lang_var.get()
        self._log(f"Langue TTS changée : {lang}", "INFO")
        if self.on_change_lang:
            self.on_change_lang(lang)

    def _on_rate_change(self, value=None) -> None:
        """Appelé lors du changement de vitesse TTS."""
        rate = self._rate_var.get()
        self._rate_label.config(text=f"{rate} mots/min")
        if self.on_change_rate:
            self.on_change_rate(rate)

    def _on_close(self) -> None:
        """Gère la fermeture propre de l'application."""
        if messagebox.askyesno("Quitter", "Voulez-vous vraiment quitter ?"):
            self._log("Fermeture de l'application...", "INFO")
            if self.on_quit:
                self.on_quit()
            self.root.after(500, self.root.destroy)

    # ------------------------------------------------------------------ #
    #  Mises à jour thread-safe                                             #
    # ------------------------------------------------------------------ #

    def _log(self, message: str, tag: str = "INFO") -> None:
        """
        Ajoute un message au journal (thread-safe via root.after).

        Args:
            message: Texte à afficher.
            tag:     Type de message (couleur) : INFO, SUCCESS, ERROR,
                     DETECTION, OCR, TRANSLATE, TTS.
        """
        def _insert():
            self._log_area.config(state="normal")
            timestamp = time.strftime("%H:%M:%S")
            self._log_area.insert("end", f"[{timestamp}] {message}\n", tag)
            self._log_area.see("end")   # Scroll automatique
            self._log_area.config(state="disabled")
        self.root.after(0, _insert)

    def log(self, message: str, tag: str = "INFO") -> None:
        """API publique thread-safe pour ajouter un message au journal."""
        self._log(message, tag)

    def update_fps(self, fps: float) -> None:
        """Met à jour l'affichage du FPS."""
        self.root.after(0, lambda: self._stat_fps.config(
            text=f"FPS: {fps:.0f}"
        ))

    def update_objects(self, objects: list) -> None:
        """Met à jour l'affichage des objets détectés."""
        txt = ", ".join(objects[:3]) if objects else "--"
        self.root.after(0, lambda: self._stat_objects.config(
            text=f"Objets: {txt}"
        ))

    def update_ocr_text(self, text: str) -> None:
        """Met à jour l'affichage du texte OCR."""
        short = text[:30] + "..." if len(text) > 30 else text
        self.root.after(0, lambda: self._stat_ocr.config(
            text=f"OCR: {short}"
        ))

    def set_status(self, status: str, color: str = "#a6e3a1") -> None:
        """Met à jour le label de statut général."""
        self.root.after(0, lambda: self._status_label.config(
            text=f"● {status}", fg=color
        ))

    # ------------------------------------------------------------------ #
    #  Boucle principale                                                    #
    # ------------------------------------------------------------------ #

    def start(self) -> None:
        """Lance la boucle principale Tkinter (bloquant — thread principal uniquement)."""
        self.root.mainloop()

    def close(self) -> None:
        """Ferme la fenêtre proprement depuis n'importe quel thread."""
        try:
            self.root.after(0, self.root.quit)
        except Exception:
            pass


# ------------------------------------------------------------------ #
#  Test standalone                                                      #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    gui = AssistantGUI(
        on_toggle_ocr         = lambda s: print(f"OCR : {s}"),
        on_toggle_translation = lambda s: print(f"Traduction : {s}"),
        on_toggle_guidance    = lambda s: print(f"Guidage : {s}"),
    )

    # Simulation de logs
    def simulate():
        time.sleep(1)
        gui.log("Démarrage de la caméra...", "INFO")
        time.sleep(1)
        gui.log("Objet détecté : chaise (gauche), porte (centre)", "DETECTION")
        gui.update_objects(["chaise", "porte"])
        gui.update_fps(28.5)
        time.sleep(2)
        gui.log("OCR : 'Sortie de secours'", "OCR")
        gui.update_ocr_text("Sortie de secours")
        time.sleep(1)
        gui.log("Traduction : 'Emergency exit'", "TRANSLATE")

    import threading
    threading.Thread(target=simulate, daemon=True).start()
    gui.start()

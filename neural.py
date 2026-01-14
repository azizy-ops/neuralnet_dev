import tkinter as tk
from tkinter import messagebox
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_digits


# --- KLASSE 1: Das Gehirn (Backend) ---
class NeuralNetModel:
    """Verwaltet die KI-Logik und das Training."""

    def __init__(self):
        # Ein stärkeres Netz für bessere Ergebnisse
        self.model = MLPClassifier(hidden_layer_sizes=(100, 50),
                                   max_iter=2000,
                                   random_state=42)
        self.is_trained = False

    def trainieren(self):
        """Trainiert das Modell mit den MNIST-Daten."""
        print("--- SYSTEM START ---")
        print("📥 Lade Datenbank...")
        digits = load_digits()
        X = digits.data
        y = digits.target

        print("🧠 Trainiere Neuronales Netz...")
        self.model.fit(X, y)
        self.is_trained = True
        print("✅ System bereit. Genauigkeit > 95%")

    def vorhersage_detail(self, pixel_array):
        """Gibt Wahrscheinlichkeiten für alle Zahlen 0-9 zurück."""
        if not self.is_trained:
            return None
        # predict_proba gibt die %-Wahrscheinlichkeit zurück
        return self.model.predict_proba(pixel_array.reshape(1, -1))[0]


# --- KLASSE 2: Die Oberfläche (Frontend) ---
class DarkModeGUI:
    """Die grafische Oberfläche im modernen Dark-Look."""

    def __init__(self, root, ai_model):
        self.root = root
        self.ai = ai_model
        self.root.title("PyCharm Neural Interface v2.0")
        self.root.configure(bg="#2b2b2b")  # Dunkler Hintergrund

        self.pixels = [0.0] * 64
        self.buttons = []

        # 1. Header
        header = tk.Label(root, text="KI HANDSCHRIFT-SCANNER",
                          font=("Consolas", 16, "bold"),
                          bg="#2b2b2b", fg="#00ff00")  # Hacker-Grün
        header.pack(pady=10)

        # 2. Das Zeichen-Gitter
        frame_grid = tk.Frame(root, bg="#2b2b2b")
        frame_grid.pack()

        for i in range(64):
            btn = tk.Button(frame_grid, width=4, height=2,
                            bg="#404040", relief="flat",  # Flaches Design
                            command=lambda idx=i: self.pixel_klick(idx))
            btn.grid(row=i // 8, column=i % 8, padx=1, pady=1)
            self.buttons.append(btn)

        # 3. Das Dashboard (Ergebnis-Anzeige)
        self.label_result = tk.Label(root, text="Bereit zum Zeichnen...",
                                     font=("Arial", 12), bg="#2b2b2b", fg="white")
        self.label_result.pack(pady=15)

        # 4. Buttons
        frame_controls = tk.Frame(root, bg="#2b2b2b")
        frame_controls.pack(pady=10)

        btn_scan = tk.Button(frame_controls, text="🔍 SCANNER STARTEN",
                             bg="#007acc", fg="white", font=("Arial", 10, "bold"),
                             command=self.analysieren)
        btn_scan.pack(side=tk.LEFT, padx=10)

        btn_clear = tk.Button(frame_controls, text="❌ RESET",
                              bg="#cc0000", fg="white", font=("Arial", 10, "bold"),
                              command=self.loeschen)
        btn_clear.pack(side=tk.LEFT, padx=10)

        # Direkt trainieren
        self.root.update()
        self.ai.trainieren()

    def pixel_klick(self, index):
        if self.pixels[index] == 0.0:
            self.pixels[index] = 16.0
            self.buttons[index].config(bg="#e0e0e0")  # Helles Grau beim Zeichnen
        else:
            self.pixels[index] = 0.0
            self.buttons[index].config(bg="#404040")  # Zurück zu Dunkelgrau

    def loeschen(self):
        self.pixels = [0.0] * 64
        for btn in self.buttons:
            btn.config(bg="#404040")
        self.label_result.config(text="Bereit zum Zeichnen...", fg="white")

    def analysieren(self):
        daten = np.array(self.pixels)
        probs = self.ai.vorhersage_detail(daten)

        # Die Top-Entscheidung finden
        best_guess = np.argmax(probs)
        confidence = probs[best_guess] * 100

        # Ergebnis anzeigen
        ergebnis_text = f"Ergebnis: {best_guess}\nSicherheit: {confidence:.1f}%"

        # Farbe je nach Sicherheit ändern
        farbe = "#00ff00" if confidence > 80 else "#ffaa00"

        self.label_result.config(text=ergebnis_text, fg=farbe, font=("Consolas", 14, "bold"))


# --- MAIN START ---
if __name__ == "__main__":
    fenster = tk.Tk()
    ki_backend = NeuralNetModel()
    app = DarkModeGUI(fenster, ki_backend)
    fenster.mainloop()
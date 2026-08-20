# GENERATED THIS FILE FROM AI TO SHOW HOW IT WORKS CONCEPTS ARE HANDWRITTEN
import tkinter as tk
from tkinter import messagebox
import numpy as np
from PIL import Image, ImageDraw, ImageOps

# --------------------------------------------------------------------
# 1. LOAD TRAINED WEIGHTS
# --------------------------------------------------------------------

try:
    weights = np.load("weights_biases.npz")
    W1 = weights["W1"]
    b1 = weights["b1"]
    W2 = weights["W2"]
    b2 = weights["b2"]
except FileNotFoundError:
    raise SystemExit(
        "Could not find 'weights_biases.npz'. "
        "Run your training script first so it saves the weights, "
        "then put that file in the same folder as this app."
    )

# --------------------------------------------------------------------
# 2. ACTIVATION FUNCTIONS (must match training exactly)
# --------------------------------------------------------------------

def relu(x):
    return np.maximum(0, x)

def softmax(x):
    x_shifted = x - np.max(x, axis=1, keepdims=True)
    exp_values = np.exp(x_shifted)
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)

def predict(image_784):
    """image_784: numpy array, shape (1, 784), values 0-1"""
    Z1 = np.dot(image_784, W1) + b1
    A1 = relu(Z1)
    Z2 = np.dot(A1, W2) + b2
    A2 = softmax(Z2)
    prediction = np.argmax(A2)
    confidence = np.max(A2)
    return prediction, confidence, A2[0]

# --------------------------------------------------------------------
# 3. DRAWING APP
# --------------------------------------------------------------------

CANVAS_SIZE = 280   # displayed drawing area (bigger = easier to draw)
BRUSH_SIZE = 18      # thickness of the pen stroke

class DigitApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Digit Recognizer")
        self.root.resizable(False, False)

        # ---- Left side: canvas ----
        left_frame = tk.Frame(root)
        left_frame.grid(row=0, column=0, padx=10, pady=10)

        tk.Label(left_frame, text="Draw a digit (0-9)", font=("Arial", 14)).pack()

        self.canvas = tk.Canvas(
            left_frame, width=CANVAS_SIZE, height=CANVAS_SIZE,
            bg="black", cursor="cross"
        )
        self.canvas.pack(pady=8)

        # In-memory PIL image that mirrors what's drawn on the canvas
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)

        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.reset_last_pos)
        self.last_x, self.last_y = None, None

        btn_frame = tk.Frame(left_frame)
        btn_frame.pack(pady=5)

        tk.Button(
            btn_frame, text="Predict", command=self.predict_digit,
            bg="#4CAF50", fg="white", font=("Arial", 12), width=10
        ).grid(row=0, column=0, padx=5)

        tk.Button(
            btn_frame, text="Clear", command=self.clear_canvas,
            bg="#f44336", fg="white", font=("Arial", 12), width=10
        ).grid(row=0, column=1, padx=5)

        # ---- Right side: results ----
        right_frame = tk.Frame(root)
        right_frame.grid(row=0, column=1, padx=10, pady=10, sticky="n")

        tk.Label(right_frame, text="Prediction", font=("Arial", 14)).pack()

        self.result_label = tk.Label(
            right_frame, text="?", font=("Arial", 60, "bold"), fg="#2196F3"
        )
        self.result_label.pack(pady=10)

        self.confidence_label = tk.Label(right_frame, text="", font=("Arial", 12))
        self.confidence_label.pack()

        # Bar-style probability breakdown for all 10 digits
        tk.Label(right_frame, text="Probabilities", font=("Arial", 11)).pack(pady=(15, 0))
        self.prob_bars = []
        self.prob_labels = []
        bars_frame = tk.Frame(right_frame)
        bars_frame.pack()

        for digit in range(10):
            row = tk.Frame(bars_frame)
            row.pack(fill="x", pady=1)

            tk.Label(row, text=str(digit), width=2, font=("Arial", 10)).pack(side="left")

            bar_bg = tk.Frame(row, width=150, height=14, bg="#e0e0e0")
            bar_bg.pack(side="left", padx=4)
            bar_bg.pack_propagate(False)

            bar_fg = tk.Frame(bar_bg, width=0, height=14, bg="#2196F3")
            bar_fg.place(x=0, y=0)
            self.prob_bars.append(bar_fg)

            pct_label = tk.Label(row, text="0%", width=5, font=("Arial", 9))
            pct_label.pack(side="left")
            self.prob_labels.append(pct_label)

    # ---- Drawing handlers ----
    def paint(self, event):
        x, y = event.x, event.y
        if self.last_x is not None:
            # Draw on the visible Tkinter canvas
            self.canvas.create_line(
                self.last_x, self.last_y, x, y,
                width=BRUSH_SIZE, fill="white",
                capstyle=tk.ROUND, smooth=True
            )
            # Draw the same stroke on the in-memory PIL image
            self.draw.line(
                [self.last_x, self.last_y, x, y],
                fill=255, width=BRUSH_SIZE
            )
        self.last_x, self.last_y = x, y

    def reset_last_pos(self, event):
        self.last_x, self.last_y = None, None

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=0)
        self.draw = ImageDraw.Draw(self.image)
        self.result_label.config(text="?")
        self.confidence_label.config(text="")
        for bar, label in zip(self.prob_bars, self.prob_labels):
            bar.config(width=0)
            label.config(text="0%")

    # ---- Prediction ----
    def predict_digit(self):
        # Check the canvas isn't blank
        if self.image.getbbox() is None:
            messagebox.showinfo("Empty canvas", "Draw a digit first!")
            return

        # Crop to the drawn content, add padding, then resize to 28x28
        # (this mirrors how MNIST digits are centered/scaled)
        bbox = self.image.getbbox()
        cropped = self.image.crop(bbox)

        # Pad to a square with some border, like MNIST's centered digits
        w, h = cropped.size
        size = max(w, h)
        pad = size // 4
        square = Image.new("L", (size + pad * 2, size + pad * 2), color=0)
        square.paste(cropped, ((size + pad * 2 - w) // 2, (size + pad * 2 - h) // 2))

        # Resize down to 28x28 (MNIST's native resolution)
        small = square.resize((28, 28), Image.LANCZOS)

        # Convert to numpy array, normalize to 0-1, flatten to 784
        arr = np.array(small).astype("float32") / 255.0
        arr = arr.reshape(1, 784)

        prediction, confidence, probs = predict(arr)

        self.result_label.config(text=str(prediction))
        self.confidence_label.config(text=f"Confidence: {confidence * 100:.1f}%")

        for digit in range(10):
            pct = probs[digit] * 100
            bar_width = int(150 * probs[digit])
            self.prob_bars[digit].config(width=bar_width)
            self.prob_labels[digit].config(text=f"{pct:.0f}%")


# --------------------------------------------------------------------
# 4. RUN THE APP
# --------------------------------------------------------------------

if __name__ == "__main__":
    root = tk.Tk()
    app = DigitApp(root)
    root.mainloop()

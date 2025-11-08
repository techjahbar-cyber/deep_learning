# app.py
import os
import io
import json
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify
from tensorflow.keras.preprocessing import image as kimage
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from PIL import Image

# ---------------------------
# Configuration
# ---------------------------
MODEL_PATH = "cats_dogs_cnn_model.pkl"
CLASS_FILE = "class_names.json"
IMG_SIZE = (160, 160)   # same as your training
DATA_DIR =  os.getcwd()+"\\dataset\\PetImages"
# ---------------------------
# Initialize Flask app
# ---------------------------
app = Flask(__name__, template_folder="templates")

# ---------------------------
# Load model and class names
# ---------------------------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

if os.path.exists(CLASS_FILE):
    with open(CLASS_FILE, "r") as f:
        class_names = json.load(f)
else:
    class_names = sorted(
        [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    )

print("✅ Model loaded.")
print("✅ Classes:", class_names)

# ---------------------------
# Preprocess helper
# ---------------------------
def preprocess_image(file) -> np.ndarray:
# EXACTLY the same as your notebook:
    img = kimage.load_img(io.BytesIO(file.read()), target_size=IMG_SIZE)  # (H,W)
    img_array = kimage.img_to_array(img)          # float32 in [0,255]
    img_batch = np.expand_dims(img_array, axis=0) # (1,H,W,3)
    # NOTE: no /255.0 and no preprocess_input
    return img_batch


# ---------------------------
# Routes
# ---------------------------
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files.get("image-file")
        if not file:
            return jsonify({"ok": False, "error": "No file uploaded"}), 400

        img_batch = preprocess_image(file)
        preds = model.predict(img_batch)
        preds = np.array(preds)

        # Debug prints to your Flask console
        print("input range:", float(img_batch.min()), float(img_batch.max()))
        print("preds shape:", preds.shape, "values:", preds[0])

        # Case A: binary sigmoid -> shape (1, 1)
        if preds.ndim == 2 and preds.shape[1] == 1:
            p1 = float(preds[0, 0])         # probability for class_names[1]
            label = class_names[1] if p1 >= 0.5 else class_names[0]
            conf = p1 if p1 >= 0.5 else (1.0 - p1)

        # Case B: two-class softmax/logits -> shape (1, 2)
        elif preds.ndim == 2 and preds.shape[1] == 2:
            row = preds[0].astype("float64")
            # if they don't look like probabilities, softmax them
            if not (0.0 <= row.min() and row.max() <= 1.0 and abs(row.sum() - 1.0) < 1e-3):
                e = np.exp(row - row.max())
                row = e / e.sum()
            idx = int(np.argmax(row))
            label = class_names[idx]
            conf = float(row[idx])

        # Fallback
        else:
            row = preds[0].ravel().astype("float64")
            idx = int(np.argmax(row))
            label = class_names[idx] if idx < len(class_names) else f"class_{idx}"
            conf = float(row[idx])

        return jsonify({
            "ok": True,
            "label": label,
            "confidence": round(conf * 100, 2),
            "raw": preds[0].tolist()
        })

    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)

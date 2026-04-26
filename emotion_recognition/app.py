"""
Emotional Facial Recognition — Flask Backend
============================================
DIP Project | Real-time emotion detection via webcam
Model input: 48x48 grayscale face patch
Supports: Keras .h5 model
"""

import os
import cv2
import base64
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

# ── Optional TF import (gracefully handle missing model) ─────────────────────
# We import TF lazily to prevent macOS segfaults on startup
TF_AVAILABLE = True

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "emotion_model_new.h5")

# Defaulting to 6 classes matching train_model.py
EMOTIONS = ["Angry", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

EMOTION_META = {
    "Angry":    {"emoji": "😠", "color": "#ef4444", "bg": "rgba(239,68,68,0.15)"},
    "Disgust":  {"emoji": "🤢", "color": "#a855f7", "bg": "rgba(168,85,247,0.15)"},
    "Fear":     {"emoji": "😨", "color": "#f97316", "bg": "rgba(249,115,22,0.15)"},
    "Happy":    {"emoji": "😊", "color": "#22c55e", "bg": "rgba(34,197,94,0.15)"},
    "Neutral":  {"emoji": "😐", "color": "#64748b", "bg": "rgba(100,116,139,0.15)"},
    "Sad":      {"emoji": "😢", "color": "#3b82f6", "bg": "rgba(59,130,246,0.15)"},
    "Surprise": {"emoji": "😲", "color": "#eab308", "bg": "rgba(234,179,8,0.15)"},
}

# ── Load cascades ─────────────────────────────────────────────────────────────
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# ── Load emotion model ────────────────────────────────────────────────────────
model = None
model_load_attempted = False

def get_model():
    global model, model_load_attempted, TF_AVAILABLE
    if model_load_attempted:
        return model
    
    model_load_attempted = True
    if TF_AVAILABLE and os.path.exists(MODEL_PATH):
        try:
            # Setting environment variables to mitigate Apple Silicon segfaults
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
            import tensorflow as tf
            # Disabling metal GPU plugin dynamically
            tf.config.set_visible_devices([], 'GPU')
            model = tf.keras.models.load_model(MODEL_PATH)
            print(f"[OK] Model loaded from {MODEL_PATH}")
        except ImportError:
            TF_AVAILABLE = False
            print("[WARN] TensorFlow not installed. Running in demo mode.")
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
    else:
        print(f"[INFO] Model not found or TF not available.")
    return model

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder="static", static_url_path="", template_folder="static")
CORS(app)


# ── Helper: preprocess face ROI ───────────────────────────────────────────────
def preprocess_face(face_roi):
    """Resize face to 48x48 grayscale, normalize, expand dims for model."""
    face = cv2.resize(face_roi, (48, 48))
    face = face.astype("float32") / 255.0
    face = np.expand_dims(face, axis=-1)   # (48, 48, 1)
    face = np.expand_dims(face, axis=0)    # (1, 48, 48, 1)
    return face


# ── Helper: demo prediction when model not available ─────────────────────────
def demo_predict():
    """Return plausible random probabilities for demo mode."""
    probs = np.random.dirichlet(np.ones(len(EMOTIONS)) * 2).tolist()
    return probs


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/status")
def status():
    # Attempt to load model on first status check
    current_model = get_model()
    return jsonify({
        "model_loaded": current_model is not None,
        "tf_available": TF_AVAILABLE,
        "emotions": EMOTIONS,
        "emotion_meta": EMOTION_META,
    })


@app.route("/api/detect", methods=["POST"])
def detect():
    """
    Accepts: JSON { "image": "<base64 data-url>" }
    Returns: JSON { "faces": [ { "box": [...], "emotion": "...", "probabilities": [...] } ] }
    """
    data = request.get_json(force=True)
    if not data or "image" not in data:
        return jsonify({"error": "No image provided"}), 400

    # ── Decode base64 frame ────────────────────────────────────────────────────
    try:
        img_str = data["image"]
        if "," in img_str:
            img_str = img_str.split(",", 1)[1]
        img_bytes = base64.b64decode(img_str)
        img_array = np.frombuffer(img_bytes, dtype=np.uint8)
        frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    except Exception as e:
        return jsonify({"error": f"Image decode failed: {e}"}), 400

    if frame is None:
        return jsonify({"error": "Could not decode image"}), 400

    # ── Convert to grayscale for face detection ────────────────────────────────
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ── Detect faces ───────────────────────────────────────────────────────────
    faces_rect = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40),
    )

    results = []
    for (x, y, w, h) in faces_rect:
        face_roi = gray[y : y + h, x : x + w]

        current_model = get_model()
        if current_model is not None:
            face_input = preprocess_face(face_roi)
            try:
                preds = current_model.predict(face_input, verbose=0)[0].tolist()
                top_idx = int(np.argmax(preds))
                print(f"[DEBUG] Raw preds: {[round(p, 2) for p in preds]} -> Top Index: {top_idx}")
            except Exception as e:
                print(f"[ERROR] Inference failed: {e}")
                preds = demo_predict()
        else:
            preds = demo_predict()

        top_idx = int(np.argmax(preds))
        emotion = EMOTIONS[top_idx]
        confidence = round(preds[top_idx] * 100, 1)

        # ── Eye Tracking ──
        # Restrict eye search to the top 60% of the face to avoid noses/mouths
        roi_half_h = int(h * 0.6)
        face_roi_upper = face_roi[0:roi_half_h, :]
        
        eyes_rect = eye_cascade.detectMultiScale(
            face_roi_upper, 
            scaleFactor=1.1, 
            minNeighbors=15, 
            minSize=(int(w*0.12), int(h*0.12))
        )
        eye_boxes = []
        for (ex, ey, ew, eh) in eyes_rect:
            eye_boxes.append([int(x + ex), int(y + ey), int(ew), int(eh)])
            
        focused = len(eyes_rect) > 0

        results.append({
            "box": [int(x), int(y), int(w), int(h)],
            "eyes": eye_boxes,
            "focused": focused,
            "emotion": emotion,
            "confidence": confidence,
            "probabilities": {EMOTIONS[i]: round(preds[i] * 100, 1) for i in range(len(EMOTIONS))},
            "meta": EMOTION_META[emotion],
        })

    return jsonify({"faces": results, "face_count": len(results)})


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n╔══════════════════════════════════════════╗")
    print("║  Emotional Facial Recognition — DIP Lab  ║")
    print("╚══════════════════════════════════════════╝")
    print(f"  Model loaded : {'YES ✓' if model else 'NO (demo mode)'}")
    print(f"  Access at    : http://127.0.0.1:5050\n")
    app.run(host="0.0.0.0", port=5050, debug=True)

# EmotiScan — Real-Time Emotional Facial Recognition
### DIP Project | Deep Learning + OpenCV + Flask

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Place Your Trained Model
Copy your trained Keras `.h5` model file to:
```
emotion_recognition/
  └── models/
        └── emotion_model.h5   ← put it here
```

> **Model expects:** Input shape `(1, 48, 48, 1)` — grayscale face patch  
> **Output:** Softmax probabilities for 7 emotions

### 3. Run the App
```bash
python app.py
```

Open your browser at → **http://127.0.0.1:5050**

---

## 🎯 Features

| Feature | Description |
|---|---|
| 🎥 Live Webcam | Real-time face detection at ~4 FPS |
| 🧠 Emotion Detection | 7 emotions: Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise |
| 📊 Probability Bars | Live confidence bar for each emotion |
| 🏷️ Face Bounding Boxes | Color-coded overlays with emotion labels |
| 🕒 Emotion History | Scrollable timeline of recent emotions |
| 📸 Snapshot | Capture and download frames with overlays |
| 🌙 Demo Mode | Works without model (random predictions) |

---

## 📁 Project Structure
```
emotion_recognition/
├── app.py                  # Flask backend
├── requirements.txt        # Python dependencies
├── models/
│   └── emotion_model.h5   # ← Your trained model goes here
├── static/
│   ├── index.html          # Main web UI
│   ├── style.css           # Dark glassmorphism styles
│   └── script.js           # Webcam + API + canvas logic
└── README.md
```

---

## 🔧 Customizing Emotions

If your model has different emotion classes, edit `app.py`:

```python
# Change this list to match your model's output order
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
```

---

## 🧪 Model Integration Notes

- Model is loaded from `models/emotion_model.h5`
- Input preprocessing: `resize → 48×48 → grayscale → /255 → expand_dims`
- Face detection: OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`)
- If no model is found, the app runs in **Demo Mode** with random predictions

---

## 📦 Requirements

```
flask>=3.0.0
flask-cors>=4.0.0
opencv-python>=4.9.0
numpy>=1.26.0
tensorflow>=2.15.0
```

"""
EmotiScan — Model Training Script
Trains a Keras CNN on the FER2013 dataset.
"""

import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.utils import to_categorical

# ── Configuration ──
CSV_PATH = "../fer20131.csv"
MODEL_SAVE_PATH = "../models/emotion_model_new.h5"
EPOCHS = 15  # Adjust based on your patience!
BATCH_SIZE = 64

# Mapping FER2013 7 classes to 6 classes (combining Disgust into Angry)
# 0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
def map_emotion(label):
    if label == 1:  # Disgust
        return 0    # Map to Angry
    elif label > 1:
        return label - 1
    return label

print("Loading dataset... (This might take a moment)")
df = pd.read_csv(CSV_PATH)

# The CSV has columns like: emotion, pixels, Usage
# We need to parse the space-separated pixels into numpy arrays
print("Parsing images...")
X = []
y = []

for index, row in df.iterrows():
    # Parse emotion label
    try:
        emotion = int(row[0]) if isinstance(row[0], (int, str)) else int(row['emotion'])
        emotion = map_emotion(emotion)
        
        # Parse pixels
        pixels = row[1] if len(row) > 1 else row['pixels']
        pixel_array = np.array(pixels.split(' '), dtype='float32')
        pixel_array = pixel_array.reshape(48, 48, 1)
        
        X.append(pixel_array)
        y.append(emotion)
    except Exception as e:
        pass

X = np.array(X) / 255.0  # Normalize to 0..1
y = to_categorical(np.array(y), num_classes=6)

print(f"Dataset loaded! Total images: {len(X)}")

# ── Build Model ──
print("Building CNN architecture...")
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Conv2D(64, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Conv2D(128, (3, 3), activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2, 2)),
    Dropout(0.25),

    Flatten(),
    Dense(256, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(6, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# ── Train Model ──
print("\n🚀 Starting training...")
history = model.fit(
    X, y,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.2,
    shuffle=True
)

# ── Save Model ──
os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
model.save(MODEL_SAVE_PATH)
print(f"\n✅ Training complete! Model saved to {MODEL_SAVE_PATH}")

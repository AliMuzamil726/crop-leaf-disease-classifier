"""Load the trained model and predict the disease for one leaf image.

Usage:
    python ml/predict.py path/to/leaf.jpg [--top 3]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_model():
    model_path = PROJECT_ROOT / "models" / "crop_disease_model.keras"
    labels = json.loads((PROJECT_ROOT / "ml" / "labels.json").read_text())
    model = tf.keras.models.load_model(model_path)
    return model, labels


def predict_image(model, labels, image_path, top=3):
    # BILINEAR resize to match the TF bilinear resize used in training
    # evaluation (see backend/app.py comment — BICUBIC cost ~4 points).
    img = Image.open(image_path).convert("RGB").resize((224, 224), Image.BILINEAR)
    # Raw pixels only: the model preprocesses internally (Rescaling layer).
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    probs = model.predict(arr, verbose=0)[0]
    order = np.argsort(probs)[::-1][:top]
    return [
        {"class": labels[i], "confidence": float(probs[i])} for i in order
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    model, labels = load_model()
    for r in predict_image(model, labels, args.image, args.top):
        print(f"{r['confidence']:.4f}  {r['class']}")


if __name__ == "__main__":
    main()

"""Crop leaf disease classifier — Flask backend.

Serves the plain-JavaScript dashboard API and the frontend itself.
Model: MobileNetV2 transfer learning on PlantVillage (38 classes).

Endpoints:
  GET  /api/health    -> status, model_loaded, num_classes
  GET  /api/classes   -> list of the classes (id, name, crop, disease, healthy)
  GET  /api/stats     -> dataset + model info for the dashboard
  POST /api/predict   -> multipart "image" -> disease prediction + analysis

Run:
    python backend/app.py            # http://localhost:5000
"""
import io
import json
import os
import sqlite3
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ML_DIR = PROJECT_ROOT / "ml"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
# Local SQLite database (database/crop_leaf.db, schema in database/schema.sql).
# Later this will be replaced by Supabase (online) with the same tables.
DB_PATH = PROJECT_ROOT / "database" / "crop_leaf.db"

app = Flask(__name__)
CORS(app)

LABELS = []
DATASET_INFO = {}
MODEL = None
MODEL_ERROR = None


def parse_class(name):
    """'Tomato___Late_blight' -> crop, disease, healthy flag."""
    healthy = name.lower().endswith("___healthy")
    if "___" in name:
        crop, disease = name.split("___", 1)
    else:
        crop, disease = name, name
    return {
        "crop": crop.replace("_", " "),
        "disease": disease.replace("_", " ").strip(),
        "healthy": healthy,
    }


def load_resources():
    global LABELS, DATASET_INFO, MODEL, MODEL_ERROR
    labels_path = ML_DIR / "labels.json"
    if labels_path.exists():
        LABELS = json.loads(labels_path.read_text())
    info_path = ML_DIR / "dataset_info.json"
    if info_path.exists():
        DATASET_INFO = json.loads(info_path.read_text())
    model_path = MODELS_DIR / "crop_disease_model.keras"
    if model_path.exists():
        try:
            import tensorflow as tf

            MODEL = tf.keras.models.load_model(model_path)
        except Exception as e:  # noqa: BLE001
            MODEL_ERROR = str(e)


def analyse(pred_class, confidence):
    info = parse_class(pred_class)
    if info["healthy"]:
        return {
            "confidence_level": "High" if confidence >= 0.8 else "Medium" if confidence >= 0.5 else "Low",
            "severity": "None",
            "recommendation": (
                f"The {info['crop']} leaf looks healthy. Keep monitoring weekly and "
                "maintain normal watering and spacing."
            ),
        }
    if confidence >= 0.8:
        level, severity = "High", "High"
    elif confidence >= 0.5:
        level, severity = "Medium", "Moderate"
    else:
        level, severity = "Low", "Uncertain"
    return {
        "confidence_level": level,
        "severity": severity,
        "recommendation": (
            f"Likely {info['disease']} on {info['crop']}. Remove affected leaves, "
            "avoid overhead watering, improve air circulation and check the plant "
            "again in 2-3 days. For a confirmed diagnosis, consult a local "
            "agriculture officer — this model was trained on lab-controlled leaf photos."
        ),
    }


def init_db():
    """Create the local SQLite database + tables if missing, seed classes."""
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(DB_PATH)
        schema = PROJECT_ROOT / "database" / "schema.sql"
        if schema.exists():
            con.executescript(schema.read_text())
        else:
            con.execute(
                "CREATE TABLE IF NOT EXISTS predictions ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, image_name TEXT, "
                "predicted_class TEXT NOT NULL, crop TEXT NOT NULL, "
                "disease TEXT NOT NULL, confidence REAL NOT NULL, "
                "top3_json TEXT, "
                "created_at TEXT NOT NULL DEFAULT (datetime('now')))"
            )
        if con.execute("SELECT COUNT(*) FROM classes").fetchone()[0] == 0:
            for i, name in enumerate(LABELS):
                info = parse_class(name)
                con.execute(
                    "INSERT INTO classes (id, name, crop, disease, healthy) "
                    "VALUES (?,?,?,?,?)",
                    (i, name, info["crop"], info["disease"],
                     1 if info["healthy"] else 0),
                )
        con.commit()
        con.close()
    except Exception:
        # The API must keep working even if the local DB is unavailable.
        pass


def log_prediction(image_name, best, info, top3):
    """Save one prediction row. Returns the row id, or None on failure."""
    try:
        con = sqlite3.connect(DB_PATH)
        cur = con.execute(
            "INSERT INTO predictions "
            "(image_name, predicted_class, crop, disease, confidence, top3_json) "
            "VALUES (?,?,?,?,?,?)",
            (image_name, best["class"], info["crop"], info["disease"],
             best["confidence"], json.dumps(top3)),
        )
        con.commit()
        row_id = cur.lastrowid
        con.close()
        return row_id
    except Exception:
        return None


def predictions_count():
    try:
        con = sqlite3.connect(DB_PATH)
        n = con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        con.close()
        return n
    except Exception:
        return 0


def recent_predictions(limit=50):
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT id, image_name, predicted_class, crop, disease, confidence, "
        "created_at FROM predictions ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    con.close()
    return [dict(r) for r in rows]


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": MODEL is not None,
        "model_error": MODEL_ERROR,
        "num_classes": len(LABELS),
    })


@app.get("/api/classes")
def classes():
    out = []
    for i, name in enumerate(LABELS):
        info = parse_class(name)
        out.append({"id": i, "name": name, **info})
    return jsonify({"classes": out})


@app.get("/api/stats")
def stats():
    by_crop = {}
    for name in LABELS:
        crop = parse_class(name)["crop"]
        by_crop[crop] = by_crop.get(crop, 0) + 1
    trained = None
    if DATASET_INFO:
        trained = DATASET_INFO.get("subset_images")
    return jsonify({
        "dataset": {
            "total_images": DATASET_INFO.get("full_dataset_images", 0),
            "classes": len(LABELS),
            "crops": len(by_crop),
            "source": DATASET_INFO.get("source", "not prepared yet — run ml/prepare_data.py"),
        },
        "model": {
            "name": "MobileNetV2",
            "input_size": 224,
            "trained_images": trained,
            "test_accuracy": (DATASET_INFO.get("model") or {}).get("test_accuracy"),
            "loaded": MODEL is not None,
        },
        "database": {
            "type": "SQLite (local)",
            "file": "database/crop_leaf.db",
            "predictions_saved": predictions_count(),
        },
        "classes_by_crop": by_crop,
    })


@app.post("/api/predict")
def predict():
    if MODEL is None:
        return jsonify({"error": "Model not loaded yet — train it first (python ml/train.py)."}), 503
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded (field 'image')."}), 400
    try:
        import numpy as np
        import tensorflow as tf

        img = Image.open(io.BytesIO(request.files["image"].read())).convert("RGB")
        # BILINEAR resize: must match the TF bilinear resize used when the
        # model was trained/evaluated. PIL's default (BICUBIC) measured
        # 87.9% on the held-out test set vs 91.7% via TF; BILINEAR recovers
        # 90.5% (see ml/field_test.py). Do not change this silently.
        img = img.resize((224, 224), Image.BILINEAR)
        # Raw pixels only: the model preprocesses internally (Rescaling layer).
        arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
        probs = MODEL.predict(arr, verbose=0)[0]
        order = np.argsort(probs)[::-1][:3]
        top3 = [{"class": LABELS[i], "confidence": float(probs[i])} for i in order]
        best = top3[0]
        info = parse_class(best["class"])
        image_name = request.files["image"].filename or None
        row_id = log_prediction(image_name, best, info, top3)
        return jsonify({
            "prediction_id": row_id,
            "predicted_class": best["class"],
            "crop": info["crop"],
            "disease": info["disease"],
            "healthy": info["healthy"],
            "confidence": best["confidence"],
            "top3": top3,
            "analysis": analyse(best["class"], best["confidence"]),
        })
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 500


@app.get("/api/history")
def history():
    try:
        limit = max(1, min(int(request.args.get("limit", 50)), 200))
    except ValueError:
        limit = 50
    try:
        return jsonify({"predictions": recent_predictions(limit)})
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 500


# Serve the plain-JavaScript dashboard if present, otherwise a hint page.
@app.get("/")
def index():
    if (FRONTEND_DIST / "index.html").exists():
        return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify({
        "message": "Crop leaf disease classifier API is running.",
        "frontend": "The dashboard lives in frontend/dist/ (plain HTML/CSS/JS).",
        "api": ["/api/health", "/api/classes", "/api/stats", "/api/predict"],
    })


@app.get("/<path:path>")
def static_files(path):
    if (FRONTEND_DIST / path).exists():
        return send_from_directory(FRONTEND_DIST, path)
    return jsonify({"error": "not found"}), 404


# Load the model at import time so WSGI servers (gunicorn, Railway,
# Render) serve predictions too — not only `python backend/app.py`.
# (Previously load_resources() ran only under __main__, so under gunicorn
# MODEL stayed None and /api/predict returned 503.)
load_resources()
init_db()

if __name__ == "__main__":
    print(f"Labels: {len(LABELS)} | Model loaded: {MODEL is not None} | Error: {MODEL_ERROR}")
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)

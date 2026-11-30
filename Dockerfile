# Crop leaf disease classifier — container image
# NOTE: the trained model (models/crop_disease_model.keras, ~10 MB) is NOT
# in git — it ships in the project ZIP. Copy it into models/ before
# building, or the container will start but /api/predict returns 503.
FROM python:3.12-slim

WORKDIR /app

# System deps: libgl1/libglib2 for Pillow/OpenCV-style image IO.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY ml/ ./ml/
COPY models/ ./models/

ENV PORT=5000
EXPOSE 5000

# One worker: TensorFlow holds ~1 GB RAM per worker; scale workers only
# with enough memory. gunicorn binds $PORT (Railway/Render set it).
CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 backend.app:app"]

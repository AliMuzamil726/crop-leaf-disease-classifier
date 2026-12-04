#!/usr/bin/env bash
# Build the deliverable ZIP: trained model + dashboard (backend + frontend),
# no datasets, no .venv, no caches.
# Usage: bash scripts/package_zip.sh   -> crop-leaf-disease-classifier.zip
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
ZIP="$ROOT/crop-leaf-disease-classifier.zip"
rm -f "$ZIP"

# Frontend is plain HTML/CSS/JS in frontend/dist/ (no build step).
# Fail loudly if it is missing so the ZIP never ships without a dashboard.
if [ ! -f frontend/dist/index.html ]; then
  echo "ERROR: frontend/dist/index.html missing — build the dashboard first." >&2
  exit 1
fi

# Stage inside the project folder, NOT /tmp: /tmp is a small tmpfs and
# copying every model variant/checkpoint there filled it, silently
# truncating later files (requirements.txt shipped empty on 1 Dec).
# Exclude non-production .keras files and checkpoint dirs during the
# copy instead of deleting them afterwards, and never swallow copy
# errors — a failed copy must fail the build.
STAGE="$(mktemp -d "$ROOT/.zip-stage.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
rsync -a --exclude='__pycache__' --exclude='node_modules' \
      backend frontend ml scripts "$STAGE/"
mkdir -p "$STAGE/models"
rsync -a --exclude='*.keras' --exclude='*_checkpoints' \
      --exclude='*.ckpt' --exclude='*.log' models/ "$STAGE/models/"
cp models/crop_disease_model.keras "$STAGE/models/"
mkdir -p "$STAGE/database"
cp database/schema.sql "$STAGE/database/"
cp README.md requirements.txt requirements-training.txt \
   requirements-deploy.txt .gitignore "$STAGE/"
cp Dockerfile DEPLOYMENT.md Procfile .dockerignore "$STAGE/"

# Fail loudly if any critical file is empty in the staging area.
for f in requirements.txt requirements-training.txt \
         requirements-deploy.txt README.md backend/app.py \
         frontend/dist/index.html frontend/dist/app.js \
         frontend/dist/styles.css ml/labels.json database/schema.sql \
         models/crop_disease_model.keras; do
  if [ ! -s "$STAGE/$f" ]; then
    echo "ERROR: $f is missing or empty in staging — not building ZIP." >&2
    exit 1
  fi
done

(cd "$STAGE" && zip -qr "$ZIP" .)
echo "ZIP ready: $ZIP ($(du -h "$ZIP" | cut -f1))"

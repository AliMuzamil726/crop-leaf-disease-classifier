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

STAGE="$(mktemp -d)"
cp -r backend frontend ml models scripts "$STAGE/" 2>/dev/null || true
cp README.md requirements.txt .gitignore "$STAGE/" 2>/dev/null || true
cp Dockerfile DEPLOYMENT.md Procfile .dockerignore "$STAGE/" 2>/dev/null || true
# Keep only the built frontend, not node_modules / sources are fine to keep;
# drop caches and stray files.
# Keep only the production model in the ZIP (the other .keras files are
# version backups kept locally, not shipped).
rm -f "$STAGE/models/crop_disease_model_v1.keras" \
      "$STAGE/models/crop_disease_model_v2.keras" \
      "$STAGE/models/crop_disease_model_v3.keras" \
      "$STAGE/models/crop_disease_model_v3_phase1.keras" 2>/dev/null || true
rm -rf "$STAGE/frontend/node_modules" "$STAGE/ml/__pycache__" \
       "$STAGE/backend/__pycache__" "$STAGE/models"/*.ckpt 2>/dev/null || true
find "$STAGE" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

(cd "$STAGE" && zip -qr "$ZIP" .)
rm -rf "$STAGE"
echo "ZIP ready: $ZIP ($(du -h "$ZIP" | cut -f1))"

# Deployment

The app is one Flask process serving the API **and** the dashboard
(`backend/app.py` loads the model at import, so it works under gunicorn
as well as `python backend/app.py`). It needs the trained model file —
`models/crop_disease_model.keras` (~10 MB) — which is **not in git**;
it ships in the project ZIP. Without it the app starts but
`/api/predict` returns 503 ("Model not loaded yet").

## Option 1 — Railway (easiest)

1. Unzip the project ZIP and push it to a GitHub repo (or deploy the
   folder directly). Make sure `models/crop_disease_model.keras` is in
   the repo/folder you deploy — it is gitignored here, so add it
   explicitly (`git add -f models/crop_disease_model.keras`) or upload
   it through the Railway dashboard.
2. Railway → New Project → Deploy from GitHub repo. Railway detects
   the `Procfile` and runs gunicorn automatically. No build config
   needed; `requirements.txt` is installed for you.
3. Set no environment variables (PORT is provided by Railway).
   The app listens on `0.0.0.0:$PORT`.

## Option 2 — Render

1. Same model-file step as above.
2. Render → New Web Service → your repo. Build command:
   `pip install -r requirements.txt`, Start command:
   `gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 backend.app:app`
   (or leave the start command empty — Render uses the `Procfile`).

## Option 3 — Docker (any VPS / cloud run)

```bash
# 1. Put the model file in place first (from the ZIP):
#    models/crop_disease_model.keras
docker build -t crop-leaf-classifier .
docker run -p 5000:5000 crop-leaf-classifier
# -> http://localhost:5000
```

The image is large (~1.5 GB) because TensorFlow is. That is normal.

## Option 4 — plain VPS (systemd + gunicorn)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # includes gunicorn
# put models/crop_disease_model.keras in place (from the ZIP)
PORT=5000 gunicorn --bind 0.0.0.0:$PORT --workers 1 --timeout 120 backend.app:app
```

## Notes

- **One worker only** unless the machine has plenty of RAM: each
  gunicorn worker loads its own TensorFlow + model (~1 GB).
- **Timeout 120s:** the first prediction after a cold start loads
  TensorFlow lazily in some setups; 120s avoids a 30s worker kill.
- **Model file:** if you deploy from git, remember the `.keras` file
  is gitignored — it must be added with `git add -f` or copied in
  separately. Check `/api/health` after deploy: `"model_loaded": true`.
- **Uploads:** `/api/predict` takes a multipart `image` field; the
  dashboard at `/` does this for you. Works best with a **leaf
  close-up** photo — see "Field testing" in the README: whole-plant
  field photos score badly (the model was trained on leaf close-ups).

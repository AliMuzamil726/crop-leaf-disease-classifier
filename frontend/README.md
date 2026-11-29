# Crop Leaf Disease Classifier — Frontend

Plain static frontend — **no React, no build tools, no npm**.
Three files in `dist/`, served as-is by the Flask backend
(`backend/app.py` serves `frontend/dist/` at `/`):

- `dist/index.html` — single page, tabs: Dashboard / Analyze Leaf / Classes
- `dist/styles.css` — clean green/white theme, plain CSS, mobile-friendly
- `dist/app.js` — plain vanilla JavaScript only

## Run

```bash
python backend/app.py   # serves the frontend at http://localhost:5000
```

Or preview the frontend alone (API calls will fail unless the backend
is also running on port 5000):

```bash
cd frontend/dist && python3 -m http.server 8000
```

## Pages

- **Dashboard** — stat cards (classes, crops, dataset images, model),
  backend status line, recent predictions (browser memory only, max 10),
  classes-per-crop chips. Renders even if the backend is down.
- **Analyze Leaf** — drag-and-drop / click-to-browse image upload with
  preview, POSTs to `/api/predict`, shows predicted disease, crop,
  confidence % with a bar, top-3 predictions, confidence level, severity
  and recommendation. Clear error if the backend is unreachable.
- **Classes** — searchable list from `/api/classes`, grouped by crop,
  filterable by crop and healthy/diseased.

## Backend API (relative `/api` paths)

- `GET /api/health`, `GET /api/classes`, `GET /api/stats`
- `POST /api/predict` — multipart form, field `image`

# Crop Leaf Disease Classifier

[![CI](https://github.com/AliMuzamil726/crop-leaf-disease-classifier/actions/workflows/ci.yml/badge.svg)](https://github.com/AliMuzamil726/crop-leaf-disease-classifier/actions/workflows/ci.yml)

![Crop Leaf Disease Classifier dashboard](https://raw.githubusercontent.com/AliMuzamil726/portfolio/main/assets/crop-leaf.png)

## Architecture

```mermaid
flowchart LR
    U[Leaf photo upload] --> F[Plain JS dashboard<br/>frontend/dist]
    F -->|REST| B[Flask backend<br/>backend/app.py]
    B --> P[Image preprocessing]
    P --> M[MobileNetV2 v3<br/>12 classes: maize, rice, wheat]
    M --> R[Disease or healthy<br/>+ confidence + analysis]
    R --> F
    T[Training scripts<br/>ml/train_v3.py] -.-> M
```

The frontend never runs the model itself: every prediction comes from the
Flask backend, so the served result always matches the production v3 model.
Accuracy figures below are measured on the held-out test set, not estimated.

A complete working web app that detects crop leaf diseases from a photo:
upload a leaf picture and the dashboard tells you the disease (or that the
leaf is healthy) with a confidence score and a short analysis — in real time.
Built for Pakistani agriculture: maize, rice and wheat (12 classes). Cotton is not in the current production model.

- **Backend:** Python + Flask (`backend/app.py`)
- **Frontend:** plain JavaScript + HTML/CSS (`frontend/dist/`, no build step)
- **Model:** MobileNetV2 transfer learning, trained on real public datasets
- **Datasets:** `ipartzix/Crop_Disease_Image_Dataset` (maize, rice, wheat)
  + `tirtho149/SAGE-sample` (cotton only) — see
  `crop-leaf-disease-classifier-DATASET-NOTES.md` in the parent folder for
  the full dataset notes, including the failed PlantVillage/TFDS download.

## Results (measured on the held-out test set, 22 images/class)

| Model | Train images | Test accuracy | Macro F1 |
| --- | --- | --- | --- |
| v1 (baseline, 29 Nov 2026) | 1,272 | 81.8% | 0.81 |
| v2 (29 Nov 2026) | 4,800 | 84.1% | 0.84 |
| **v3 (current, 30 Nov 2026)** | **7,051** | **91.7%** | **0.92** |
| v4 (30 Nov 2026) | 9,249 | 78.0% | 0.76 |
| v4b — v4 without noise (30 Nov 2026) | 9,249 | 90.2% | 0.90 |
| v4-cotton — 17 classes incl. cotton (30 Nov 2026) | 10,412 | 90.1% | 0.90 |

v3 adds: 600 images/class (same test set as v1/v2, byte-identical),
sample weights ×2 for the weak classes, and evaluation of both the
frozen-base and fine-tuned checkpoints (fine-tuned won: 91.7% vs 87.9%).
Weakest class in v3: Rice Leaf Blast F1 0.76 (recall 0.64). Everything
else is ≥0.84. The ≥90% target is reached. See `ml/train_v3.py` and
`ml/training_history_v3.json`. Older models are kept in `models/` as
`crop_disease_model_v1.keras` / `_v2.keras`.

**v4 experiments (30 Nov 2026) — v3 stays production.** v4 added more
data (800/class) and a GaussianNoise layer to fight sensor noise, but
it REGRESSED to 78.0% — Rice Leaf Blast collapsed to F1 0.09. The
ablation v4b (same recipe, noise off) recovered to 90.2% (Rice Leaf
Blast F1 0.78), proving the noise layer was the problem — but still
below v3, so no swap. v4-cotton (17 classes, cotton from Project-AgML)
scored 90.1% overall and **92.7% on the 5 cotton classes** (Alternaria
0.89, Bacterial Blight 0.90, Fusarium Wilt 0.93, Healthy 1.00,
Verticillium 0.91), but the original 12 classes dropped to 89.0%, so
cotton is not in the production model yet. See `ml/train_v4.py`
(the `--noise 0` flag and `--tag v4_cotton` variant) and
`ml/resume_v4b_phase2.py` / `ml/resume_v4_cotton_phase2.py` — both
runs were interrupted by VM reboots and resumed exactly from their
phase-1 checkpoints.

**Serving path vs training pipeline:** the 91.7% above is measured
through TensorFlow's image pipeline. The dashboard path (PIL resize)
measured **90.5%** on the same test set after a fix on 30 Nov 2026 —
before the fix it was 87.9%, because PIL's default BICUBIC resize does
not match TF's bilinear resize. `backend/app.py` and `ml/predict.py`
now resize with `Image.BILINEAR` on purpose; see `ml/field_test.py`.

## Field testing (30 Nov 2026)

`python ml/field_test.py` — full numbers in
`models/field_test_report_v3.json`. Same 264-image test set, re-rendered
as field phone photos, plus 74 real farmer field photos
(`Rahul5505/Crop_Disease_Images`, CC BY 4.0):

| Condition | Accuracy |
| --- | --- |
| Clean (dashboard path) | 90.5% |
| Bright sunlight / shade / low contrast | 86.7–87.9% |
| Phone JPEG compression | 89.8% |
| Motion blur | 75.0% |
| Sensor noise | 53.8% |
| Harsh field (bright + blur + noise) | 60.6% |
| **Real field photos (whole plant, 74 imgs)** | **6.8%** |

Honest conclusion: the model is reliable on **leaf close-ups** in
normal light (90.5%), degrades with blur/noise, and **fails on
whole-plant field photos** (6.8%, often confidently wrong) — it was
trained on lab-style leaf close-ups and has never seen soil,
background clutter or distant plants. Use a leaf close-up in the
dashboard; field-photo robustness needs field training data before
the model can be trusted in the field. That is the next improvement
step, not a hidden limitation.

**Field-training experiments v5 / v5b / v6 (30 Nov 2026) — v3 stays
production.** Three fine-tunes from v3 on real field photos (12,605
free field images: PlantDoc corn, Maize foliar diseases, AgML rice,
Zenodo wheat; v6 added 4,467 Paddy Doctor rice field photos), all
measured on the same 264-image lab test set and the same 74 real
field photos:

| Model | Field training data | Lab test | Real field photos (74) |
| --- | --- | --- | --- |
| v5 (30 Nov 2026) | 4,990 field + 4,800 lab anchor | 89.4% | 24.3% (18/74) |
| v5b (30 Nov 2026) | v5 + wide-shot augmentation, full lab anchor | 87.5% | 27.0% (20/74) |
| v6 (30 Nov 2026) | v5b + Paddy Doctor rice field photos | 87.5% | 20.3% (15/74) |

Field accuracy improved from v3's 6.8% to at best 27.0% — far from
the 90% field target — and every variant dropped lab accuracy below
v3's 91.7%, so none was swapped in. Rice Leaf Blast on field photos
went 0/6 (v3) → 6/6 (v5b and v6), but healthy whole-plant photos
still fail (Wheat Healthy 4/34, Maize Healthy 0/11 in v5b). Adding
more rice field photos (v6) made it worse — the extra whole-plant
rice data biased the model further toward rice. Conclusion: the 90%
field target needs whole-plant healthy wheat/maize field photos,
which no free source has. Field training is on hold until real crop
datasets are provided; lab finalize (v3, 91.7%) was decided 1 Dec
2026. Full numbers in `models/field_test_report_v5.json`, `_v5b.json`
and `_v6.json`.

## What it detects

12 classes across 3 crops — Maize (6), Rice (3) and Wheat (3) — each
as healthy or with a specific disease (e.g. Maize common rust, Rice
brown spot, Wheat yellow rust). The full class list is in
`ml/labels.json`. **Cotton is pending:** its only ungated dataset
(`tirtho149/SAGE-sample`, downloaded via curl) has just 74 images
across 14 classes (~5/class) — too few to train or evaluate — so
cotton is NOT in the v3 model. A bigger cotton dataset is now proven
usable: Project-AgML (1,373 images, 5 classes, CC-BY-NC-4.0) — the
17-class v4-cotton run scored 92.7% on cotton classes (see Results
above), but it is not in the production model yet because the original
12 classes dropped to 89.0%. The model + backend are generic across
`ml/labels.json`, so retraining is just rerun prepare + train.

## Quick start (dashboard)

Use Python 3.11 or 3.12. The trained model is already included in the
ZIP, so training packages are not needed just to run the dashboard.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python backend/app.py
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python backend/app.py
```

Open http://localhost:5000. The frontend is plain HTML/CSS/JS in
`frontend/dist/` — no build step and no npm.

## Retraining (optional)

Install the separate training dependencies, then prepare data and train:

```bash
pip install -r requirements-training.txt
python ml/prepare_data.py
python ml/train.py --epochs 5
```

## Deployment

See `DEPLOYMENT.md` — Railway, Render, Docker (`Dockerfile` +
`Procfile`, gunicorn) or a plain VPS. The model file
(`models/crop_disease_model.keras`) is not in git; download it from the
[v1.0 release](https://github.com/AliMuzamil726/crop-leaf-disease-classifier/releases/tag/v1.0)
and place it in `models/` before deploying, or `/api/predict` returns 503.
Check `/api/health` after deploy: `"model_loaded": true`.

## API

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/health` | GET | Status, model loaded?, number of classes |
| `/api/classes` | GET | The 12 classes (crop, disease, healthy?) |
| `/api/stats` | GET | Dataset + model stats for the dashboard |
| `/api/predict` | POST | Multipart field `image` → `prediction_id`, disease, confidence, top-3, analysis |
| `/api/history?limit=50` | GET | Recent predictions saved in the local database (`limit` is capped at 200) |

## Database (local SQLite for now)

Local SQL database: `database/crop_leaf.db` (SQLite), schema in
`database/schema.sql`. The backend creates it on startup if missing.
Every `/api/predict` call saves one row in `predictions`
(image, predicted class, crop, disease, confidence, time).
`classes` holds the 12 classes; `feedback` holds user corrections
of a prediction (for future retraining). See `/api/history` and the
`predictions_saved` count in `/api/stats`.
Later this will be replaced by Supabase (online) with the same
tables — the app code will switch to the Supabase API, the data stays.

## Project layout

```
crop-leaf-disease-classifier/
├── backend/app.py          # Flask API + serves the dashboard
├── frontend/dist/          # Plain JS dashboard: index.html, app.js, styles.css
├── Dockerfile              # container image (gunicorn, see DEPLOYMENT.md)
├── DEPLOYMENT.md           # Railway / Render / Docker / VPS instructions
├── Procfile                # gunicorn start command for Railway/Render
├── ml/
│   ├── prepare_data.py     # HF downloads + capped subset (maize/rice/wheat/cotton)
│   ├── train.py            # MobileNetV2 transfer learning
│   ├── predict.py          # CLI prediction for one image
│   ├── field_test.py       # field-style robustness + real field-photo test
│   ├── labels.json         # 12 class names (generated by prepare_data.py)
│   └── dataset_info.json   # dataset + subset stats
├── models/                 # trained model (crop_disease_model.keras) — not in git
├── data/                   # downloaded dataset + subset — not in git
├── scripts/
│   ├── package_zip.sh      # builds the deliverable ZIP (model + dashboard)
│   ├── verify_datasets.py  # checks HF dataset availability (metadata only)
│   └── inspect_sources.py  # per-source class inspection
├── requirements.txt        # dashboard/API runtime dependencies
├── requirements-training.txt # optional retraining dependencies
└── requirements-deploy.txt # Linux deployment dependencies (gunicorn)
```

## Notes & limitations

- The model is trained on a **capped subset** (max 150 images per class
  for maize/rice/wheat, all available cotton images) — see
  `ml/dataset_info.json` for the exact counts used.
- Cotton is the weak spot: only 74 images across 14 classes in the
  ungated SAGE-sample — verified by reading the cached Parquet files
  (file 0: 15 cotton images, file 1: 10). That is ~5 images/class, too
  few to train or even evaluate, so cotton is NOT in the v2 model.
  The download itself is now solved: plain `curl` fetched
  train-00001 (564 MB) in ~3.5 min where `hf_hub_download` stalled —
  the earlier failures were the HF/Xet client plus /tmp being a 512 MB
  tmpfs. A bigger cotton dataset is needed before cotton can be added
  (the best cotton sets on Hugging Face are gated and need a free
  account login to accept their terms).
- ipartzix photos come from PlantVillage + Mendeley sources (controlled
  and semi-controlled settings). Field photos with cluttered backgrounds
  perform much worse — measured 30 Nov 2026: 6.8% on 74 real farmer
  field photos (see "Field testing" above). Use leaf close-ups only
  until field training data is added.
- Dataset and trained model files are excluded from git (see `.gitignore`);
  they ship in the ZIP deliverable, not in the repository.

## Credits

- `ipartzix/Crop_Disease_Image_Dataset` (CC BY 4.0) — maize, rice, wheat.
  Built from PlantVillage (Mohanty, Hughes & Salathé, 2016,
  https://arxiv.org/abs/1511.08060) and Mendeley's 15-crop dataset.
- `tirtho149/SAGE-sample` — cotton classes (SAGE: Scalable Agentic Grounded
  Evaluation for Crop Disease Diagnosis, 2026).

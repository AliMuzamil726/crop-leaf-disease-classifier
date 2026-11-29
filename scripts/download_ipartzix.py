"""Download the 12 focus-crop folders of ipartzix/Crop_Disease_Image_Dataset.

Why not `load_dataset`? The Hugging Face auto-converted Parquet for this
dataset is broken — it contains only 2 of the 19 classes
(Corn Leaf_Spot + Maize_Streak_Virus). So we snapshot the raw image
folders instead (12,574 images, ~850 MB). Resumable: re-running skips
files already downloaded.

Usage:
    python scripts/download_ipartzix.py
"""
from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PATTERNS = [
    "Corn_(Maize)___Gray_Leaf_Spot_(Cercospora)/*",
    "Corn_(Maize)___Common_Rust/*",
    "Corn_(Maize)___Healthy/*",
    "Corn_(Maize)___Northern_Leaf_Blight/*",
    "Corn_(Maize)___Leaf_Spot/*",
    "Corn_(Maize)___Maize_Streak_Virus/*",
    "Rice___Brown_Spot/*",
    "Rice___Leaf_Blast/*",
    "Rice___Healthy/*",
    "Wheat___Brown_Rust/*",
    "Wheat___Yellow_Rust/*",
    "Wheat___Healthy/*",
]

if __name__ == "__main__":
    path = snapshot_download(
        "ipartzix/Crop_Disease_Image_Dataset",
        repo_type="dataset",
        local_dir=str(PROJECT_ROOT / "data" / "ipartzix_raw"),
        allow_patterns=PATTERNS,
        max_workers=8,
    )
    n = sum(1 for _ in (PROJECT_ROOT / "data" / "ipartzix_raw").rglob("*") if _.is_file())
    print(f"Done: {n} files -> {path}")

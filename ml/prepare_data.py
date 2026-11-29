"""Download the focus-crop datasets and build a capped, stratified subset.

Focus crops (Muzamil, 29 Nov 2026): cotton, rice, wheat, maize.

Sources (all public Hugging Face datasets, no login needed):
- Maize / Rice / Wheat: `ipartzix/Crop_Disease_Image_Dataset`
  (22,169 images, 19 classes, CC BY 4.0). We keep only the
  Corn (maize), Rice and Wheat classes (12 classes, 12,574 images):
    Maize: Gray Leaf Spot (Cercospora), Common Rust, Healthy,
           Northern Leaf Blight, Leaf Spot, Maize Streak Virus
    Rice:  Brown Spot, Leaf Blast, Healthy
    Wheat: Brown Rust, Yellow Rust, Healthy
  The HF Parquet conversion of this dataset is broken (only 2 classes),
  so we snapshot the raw folders with scripts/download_ipartzix.py.
- Cotton: `tirtho149/SAGE-sample` (1,848 images, 10 crops; Cotton =
  14 disease classes, 74 images total). Cotton images are small
  (64 px) field photos — kept as-is and upscaled to 224x224 at train
  time; cotton accuracy will be limited by the tiny sample until more
  cotton data is added during the week.

NOT used: TFDS `plant_village` — its Mendeley download returned a
1.16 KiB error page instead of the 827 MB zip (checksum mismatch),
so the TFDS route is broken on this machine. PlantVillage is not
needed anyway: ipartzix already contains PlantVillage-derived
maize/rice/wheat images.

Output: data/subset/{train,val,test}/<Crop___Disease>/*.jpg,
ml/labels.json, ml/dataset_info.json, data/test_samples/ (2/class).

Usage:
    python ml/prepare_data.py [--max-per-class 150]
"""
import argparse
import json
import random
import shutil
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SUBSET_DIR = DATA_DIR / "subset"
SAMPLES_DIR = DATA_DIR / "test_samples"

# ipartzix folder names -> unified "Crop___Disease" label
FOCUS_PREFIXES = ("Corn_(Maize)___", "Rice___", "Wheat___")
RENAME_CROP = {"Corn_(Maize)": "Maize"}


def unify_label(raw_name):
    """'Corn_(Maize)___Common_Rust' -> 'Maize___Common_Rust'."""
    crop, _, disease = raw_name.partition("___")
    crop = RENAME_CROP.get(crop, crop)
    return f"{crop}___{disease}"


def load_all_splits(name, **kw):
    """Load every available split and concatenate them.

    HF parquet conversions sometimes expose only one split (ipartzix has
    only 'validation'); we pool all splits and do our own train/val/test
    split later, so never hard-code a split name.
    """
    from datasets import load_dataset, concatenate_datasets

    dsd = load_dataset(name, **kw)
    print(f"{name}: available splits {list(dsd.keys())}")
    return concatenate_datasets([dsd[s] for s in dsd])


def load_ipartzix():
    """Read the raw ipartzix folder tree (snapshot-downloaded locally).

    NOTE: the HF auto-converted Parquet for this dataset is BROKEN — it
    contains only 2 of the 19 classes (Corn Leaf_Spot + Maize_Streak_Virus).
    So we snapshot the raw image folders instead (see
    scripts/download_ipartzix.py) and read them from disk. Returns
    {label: [Path, ...]} — paths, not PIL images, to keep RAM low.
    """
    raw_dir = DATA_DIR / "ipartzix_raw"
    if not raw_dir.exists():
        raise SystemExit(
            "data/ipartzix_raw/ missing — run: "
            "python scripts/download_ipartzix.py"
        )
    kept = {}
    for folder in sorted(raw_dir.iterdir()):
        if not folder.is_dir() or not folder.name.startswith(FOCUS_PREFIXES):
            continue
        label = unify_label(folder.name)
        imgs = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        kept.setdefault(label, []).extend(imgs)
    print(f"ipartzix: kept {sum(len(v) for v in kept.values())} images in {len(kept)} classes")
    return kept


def load_cotton_sage():
    ds = load_all_splits("tirtho149/SAGE-sample")
    kept = {}
    for ex in ds:
        if ex["crop"] == "Cotton":
            kept.setdefault(f"Cotton___{ex['disease']}", []).append(ex["image"])
    print(f"SAGE-sample cotton: {sum(len(v) for v in kept.values())} images in {len(kept)} classes")
    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-class", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-cotton", action="store_true",
        help="Skip the SAGE cotton download (use when the HF CDN stalls; "
             "cotton classes can be added later — train.py is generic).",
    )
    args = parser.parse_args()
    random.seed(args.seed)

    by_label = load_ipartzix()
    if args.no_cotton:
        print("Skipping cotton (--no-cotton): 12 ipartzix classes only.")
    else:
        for label, imgs in load_cotton_sage().items():
            by_label.setdefault(label, []).extend(imgs)

    labels = sorted(by_label)
    if SUBSET_DIR.exists():
        shutil.rmtree(SUBSET_DIR)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for f in SAMPLES_DIR.glob("*"):
        f.unlink()

    counts = {}
    split_counts = {"train": 0, "val": 0, "test": 0}
    for label in labels:
        imgs = by_label[label][:]
        random.shuffle(imgs)
        capped = imgs[: args.max_per_class]
        counts[label] = len(capped)
        n = len(capped)
        n_test = max(1, round(n * 0.15)) if n >= 7 else 1
        n_val = max(1, round(n * 0.15)) if n >= 7 else 1
        n_test = min(n_test, n - 2) if n >= 3 else 1
        n_val = min(n_val, n - n_test - 1) if n >= 3 else 0
        test_imgs = capped[:n_test]
        val_imgs = capped[n_test:n_test + n_val]
        train_imgs = capped[n_test + n_val:]
        for split, subset in (("train", train_imgs), ("val", val_imgs), ("test", test_imgs)):
            if not subset:
                continue
            out = SUBSET_DIR / split / label
            out.mkdir(parents=True, exist_ok=True)
            for j, item in enumerate(subset):
                img = Image.open(item) if isinstance(item, Path) else item
                img.convert("RGB").save(out / f"{j:04d}.jpg", quality=90)
            split_counts[split] += len(subset)
        for j, item in enumerate(test_imgs[:2]):
            img = Image.open(item) if isinstance(item, Path) else item
            img.convert("RGB").save(SAMPLES_DIR / f"{label}_{j}.jpg", quality=90)

    total = sum(counts.values())
    info = {
        "sources": {
            "maize_rice_wheat": "ipartzix/Crop_Disease_Image_Dataset (CC BY 4.0)",
            "cotton": "tirtho149/SAGE-sample (Cotton only)",
        },
        # keys the backend (/api/stats) reads:
        "source": "ipartzix/Crop_Disease_Image_Dataset (CC BY 4.0)"
                  + ("" if args.no_cotton else " + tirtho149/SAGE-sample (Cotton)"),
        "full_dataset_images": sum(len(v) for v in by_label.values()),
        "num_classes": len(labels),
        "max_per_class": args.max_per_class,
        "subset_images": total,
        "split_counts": split_counts,
        "per_class": counts,
        "labels": labels,
        "note": "TFDS plant_village download failed (Mendeley checksum mismatch); not used.",
    }
    (PROJECT_ROOT / "ml" / "labels.json").write_text(json.dumps(labels, indent=2))
    (PROJECT_ROOT / "ml" / "dataset_info.json").write_text(json.dumps(info, indent=2))
    print(f"Done: {total} images across {len(labels)} classes -> {SUBSET_DIR}")
    print(f"Splits: {split_counts}")


if __name__ == "__main__":
    main()

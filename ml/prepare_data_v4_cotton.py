"""Build the v4-cotton subset: 17 classes (12 ipartzix + 5 cotton).

The 12 ipartzix classes reuse the v4 splits exactly (val 40/class, test
22/class, byte-identical to subset_v4; train 800/class). Cotton classes
(Project-AgML raw, CC-BY-NC-4.0) use test 22/class, val 20/class, train =
the rest (Alternaria 131, Bacterial 176, Fusarium 295, Healthy 291,
Verticillium 270). Shuffle seed 42 throughout.

Output: data/subset_v4_cotton/{train,val,test}/<Crop___Disease>/*.jpg,
ml/dataset_info_v4_cotton.json, ml/labels_cotton.json (17 labels, sorted).

Usage:
    python ml/prepare_data_v4_cotton.py
"""
import hashlib
import json
import random
import shutil
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SUBSET_DIR = DATA_DIR / "subset_v4_cotton"

FOCUS_PREFIXES = ("Corn_(Maize)___", "Rice___", "Wheat___")
RENAME_CROP = {"Corn_(Maize)": "Maize"}


def unify_label(raw_name):
    crop, _, disease = raw_name.partition("___")
    crop = RENAME_CROP.get(crop, crop)
    return f"{crop}___{disease}"


def load_ipartzix():
    raw_dir = DATA_DIR / "ipartzix_raw"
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
    print(f"ipartzix: {sum(len(v) for v in kept.values())} images in {len(kept)} classes")
    return kept


def load_cotton():
    raw_dir = DATA_DIR / "cotton_raw"
    kept = {}
    for folder in sorted(raw_dir.iterdir()):
        if not folder.is_dir():
            continue
        imgs = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        kept.setdefault(folder.name, []).extend(imgs)
    print(f"cotton: {sum(len(v) for v in kept.values())} images in {len(kept)} classes")
    return kept


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    # IMPORTANT: the 12 ipartzix labels MUST be shuffled in exactly the same
    # order and RNG state as prepare_data_v4.py (sorted labels, seed 42),
    # otherwise the val/test splits change and the numbers stop being
    # comparable to v3/v4. Cotton is shuffled separately afterwards (seed 43)
    # so it cannot disturb the ipartzix RNG sequence.
    ipartzix = load_ipartzix()
    cotton = load_cotton()
    labels = sorted(list(ipartzix) + list(cotton))

    if SUBSET_DIR.exists():
        shutil.rmtree(SUBSET_DIR)

    counts = {}
    split_counts = {"train": 0, "val": 0, "test": 0}

    def write_split(label, imgs):
        if label.startswith("Cotton___"):
            n_test, n_val, n_train = 22, 20, None  # train = rest
        else:
            n_test, n_val, n_train = 22, 40, 800  # same as v4
        test_imgs = imgs[:n_test]
        val_imgs = imgs[n_test:n_test + n_val]
        train_imgs = (imgs[n_test + n_val:]
                      if n_train is None
                      else imgs[n_test + n_val:n_test + n_val + n_train])
        counts[label] = {
            "train": len(train_imgs), "val": len(val_imgs),
            "test": len(test_imgs), "total_available": len(imgs),
        }
        for split, subset in (("train", train_imgs), ("val", val_imgs), ("test", test_imgs)):
            out = SUBSET_DIR / split / label
            out.mkdir(parents=True, exist_ok=True)
            for j, item in enumerate(subset):
                img = Image.open(item).convert("RGB")
                img.save(out / f"{j:04d}.jpg", quality=90)
            split_counts[split] += len(subset)

    random.seed(42)
    for label in sorted(ipartzix):
        imgs = ipartzix[label][:]
        random.shuffle(imgs)
        write_split(label, imgs)
    random.seed(43)
    for label in sorted(cotton):
        imgs = cotton[label][:]
        random.shuffle(imgs)
        write_split(label, imgs)

    # Verify the 12 ipartzix val/test sets are byte-identical to subset_v4.
    mismatches = 0
    for split in ("val", "test"):
        for label in labels:
            if label.startswith("Cotton___"):
                continue
            old = sorted((DATA_DIR / "subset_v4" / split / label).glob("*.jpg"))
            new = sorted((SUBSET_DIR / split / label).glob("*.jpg"))
            if len(old) != len(new):
                mismatches += 1
                continue
            for o, n in zip(old, new):
                if md5(o) != md5(n):
                    mismatches += 1
    print(f"12-class val/test identity check vs subset_v4: {mismatches} mismatched files (0 = identical)")

    total = sum(split_counts.values())
    info = {
        "sources": {
            "maize_rice_wheat": "ipartzix/Crop_Disease_Image_Dataset (CC BY 4.0)",
            "cotton": "Project-AgML/cotton_leaf_disease_classification, raw config (CC-BY-NC-4.0), 1,373 images, 5 classes",
        },
        "num_classes": len(labels),
        "train_per_class": "800 (ipartzix) / rest (cotton)",
        "val_per_class": "40 (ipartzix) / 20 (cotton)",
        "test_per_class": 22,
        "subset_images": total,
        "split_counts": split_counts,
        "per_class": counts,
        "labels": labels,
        "note": "v4-cotton subset: 17 classes. 12-class val/test byte-identical to v4.",
    }
    (PROJECT_ROOT / "ml" / "dataset_info_v4_cotton.json").write_text(json.dumps(info, indent=2))
    (PROJECT_ROOT / "ml" / "labels_cotton.json").write_text(json.dumps(labels, indent=2))
    print(f"Done: {total} images across {len(labels)} classes -> {SUBSET_DIR}")
    print(f"Splits: {split_counts}")


if __name__ == "__main__":
    main()

"""Build the v2 subset for the accuracy push (90% target).

Same 12 classes and SAME test set as the v1 baseline, so test accuracy
is directly comparable:
- Reproduce the baseline shuffle exactly (random.seed(42), sorted labels,
  shuffle the full per-class list). Baseline test = shuffled[:22].
- v2: test = shuffled[:22] (verified byte-identical to data/subset/test),
  val = shuffled[22:62] (40/class), train = shuffled[62:462] (400/class).
- Smallest class (Maize Gray Leaf Spot) has 513 images, so 462 fits all.

Output: data/subset_v2/{train,val,test}/<Crop___Disease>/*.jpg,
ml/dataset_info_v2.json. labels.json is unchanged (same 12 labels).

Usage:
    python ml/prepare_data_v2.py [--train-per-class 400] [--val-per-class 40]
"""
import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SUBSET_DIR = DATA_DIR / "subset_v2"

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


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=400)
    parser.add_argument("--val-per-class", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)

    by_label = load_ipartzix()
    labels = sorted(by_label)
    n_test = 22  # MUST match the v1 baseline test size per class

    if SUBSET_DIR.exists():
        shutil.rmtree(SUBSET_DIR)

    counts = {}
    split_counts = {"train": 0, "val": 0, "test": 0}
    for label in labels:
        imgs = by_label[label][:]
        random.shuffle(imgs)  # same order as baseline (seed 42, sorted labels)
        test_imgs = imgs[:n_test]
        val_imgs = imgs[n_test:n_test + args.val_per_class]
        train_imgs = imgs[n_test + args.val_per_class:
                          n_test + args.val_per_class + args.train_per_class]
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

    # Verify the test set is byte-identical to the v1 baseline test set.
    old_test = DATA_DIR / "subset" / "test"
    mismatches = 0
    for label in labels:
        old = sorted((old_test / label).glob("*.jpg"))
        new = sorted((SUBSET_DIR / "test" / label).glob("*.jpg"))
        if len(old) != len(new):
            print(f"TEST COUNT MISMATCH {label}: old {len(old)} new {len(new)}")
            mismatches += 1
            continue
        for o, n in zip(old, new):
            if md5(o) != md5(n):
                mismatches += 1
    print(f"Test-set identity check: {mismatches} mismatched files "
          f"(0 = identical to v1 baseline test set)")

    total = sum(split_counts.values())
    info = {
        "sources": {
            "maize_rice_wheat": "ipartzix/Crop_Disease_Image_Dataset (CC BY 4.0)",
            "cotton": "not included (SAGE-sample download stalled; 74 imgs / 14 classes too sparse)",
        },
        "source": "ipartzix/Crop_Disease_Image_Dataset (CC BY 4.0)",
        "full_dataset_images": sum(len(v) for v in by_label.values()),
        "num_classes": len(labels),
        "train_per_class": args.train_per_class,
        "val_per_class": args.val_per_class,
        "test_per_class": n_test,
        "subset_images": total,
        "split_counts": split_counts,
        "per_class": counts,
        "labels": labels,
        "note": "v2 subset: same held-out test set as v1 baseline (22/class, "
                "byte-identical), larger train/val for the 90% accuracy push.",
    }
    (PROJECT_ROOT / "ml" / "dataset_info_v2.json").write_text(json.dumps(info, indent=2))
    print(f"Done: {total} images across {len(labels)} classes -> {SUBSET_DIR}")
    print(f"Splits: {split_counts}")


if __name__ == "__main__":
    main()

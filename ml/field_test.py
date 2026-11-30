"""Field-style robustness test for the crop-leaf v3 model.

Two parts, both measured against the REAL v3 model
(models/crop_disease_model.keras), never on training data:

A. Synthetic field conditions on the held-out test set
   (data/subset_v3/test, 264 images, 22/class): the same test images
   re-rendered as a phone photo in the field would look — harsh sunlight,
   shade, low contrast, motion blur, JPEG compression, sensor noise, and
   a combined "harsh field" case.
B. Real field photos: 74 farmer phone photos from
   Rahul5505/Crop_Disease_Images (CC BY 4.0, real smallholder plots in
   India), mapped to our 12 classes where the expert diagnosis matches
   (see data/field_photos/manifest.csv). These are whole-plant photos
   with cluttered backgrounds — much harder than the lab-style training
   photos — so this is the honest out-of-distribution check.

Usage:
    python ml/field_test.py [--test-dir data/subset_v3/test]
                            [--field-dir data/field_photos]
                            [--out models/field_test_report_v3.json]
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def degrade(img, condition):
    """Apply one field-style degradation to a PIL RGB image."""
    if condition == "clean":
        return img
    if condition == "bright_sunlight":
        return ImageEnhance.Brightness(img).enhance(1.4)
    if condition == "shade":
        return ImageEnhance.Brightness(img).enhance(0.6)
    if condition == "low_contrast":
        return ImageEnhance.Contrast(img).enhance(0.6)
    if condition == "motion_blur":
        return img.filter(ImageFilter.GaussianBlur(radius=2))
    if condition == "jpeg_phone":
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=40)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if condition == "sensor_noise":
        arr = np.asarray(img).astype(np.float32)
        noise = np.random.normal(0, 25, arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    if condition == "harsh_field":  # bright + blur + noise together
        out = ImageEnhance.Brightness(img).enhance(1.3)
        out = out.filter(ImageFilter.GaussianBlur(radius=1.5))
        arr = np.asarray(out).astype(np.float32)
        noise = np.random.normal(0, 20, arr.shape)
        return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    raise ValueError(condition)


CONDITIONS = [
    "clean",
    "bright_sunlight",
    "shade",
    "low_contrast",
    "motion_blur",
    "jpeg_phone",
    "sensor_noise",
    "harsh_field",
]


def batch_predict(model, images, batch_size=32):
    """images: list of PIL RGB images -> (n, n_classes) probabilities."""
    arr = np.stack(
        # BILINEAR: matches the TF bilinear resize used in training
        # evaluation (BICUBIC measured 87.9% vs 91.7% TF on the test set).
        [np.asarray(im.resize((224, 224), Image.BILINEAR), dtype=np.float32) for im in images]
    )
    return model.predict(arr, batch_size=batch_size, verbose=0)


def evaluate(model, labels, items, condition):
    """items: list of (PIL image, true label index). Returns metrics dict."""
    from sklearn.metrics import accuracy_score, f1_score

    y_true, y_pred = [], []
    for i in range(0, len(items), 32):
        chunk = items[i : i + 32]
        imgs = [degrade(im, condition) for im, _ in chunk]
        probs = batch_predict(model, imgs)
        y_pred.extend(int(p) for p in np.argmax(probs, axis=1))
        y_true.extend(t for _, t in chunk)
    return {
        "condition": condition,
        "n": len(items),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "correct": int(sum(a == b for a, b in zip(y_true, y_pred))),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-dir", default="data/subset_v3/test")
    parser.add_argument("--field-dir", default="data/field_photos")
    parser.add_argument("--out", default="models/field_test_report_v3.json")
    args = parser.parse_args()

    import tensorflow as tf

    np.random.seed(42)
    labels = json.loads((PROJECT_ROOT / "ml" / "labels.json").read_text())
    label_to_idx = {name: i for i, name in enumerate(labels)}
    model = tf.keras.models.load_model(PROJECT_ROOT / "models" / "crop_disease_model.keras")
    print(f"Model loaded: {len(labels)} classes")

    # ---- Part A: synthetic degradations on the held-out test set ----
    test_items = []
    test_dir = PROJECT_ROOT / args.test_dir
    for class_dir in sorted(test_dir.iterdir()):
        if class_dir.name not in label_to_idx:
            continue
        for img_path in sorted(class_dir.glob("*.jpg")):
            test_items.append((Image.open(img_path).convert("RGB"), label_to_idx[class_dir.name]))
    print(f"Part A: {len(test_items)} held-out test images")
    part_a = [evaluate(model, labels, test_items, c) for c in CONDITIONS]
    for r in part_a:
        print(f"  {r['condition']:<16} acc={r['accuracy']:.3f}  macroF1={r['macro_f1']:.3f}  ({r['correct']}/{r['n']})")

    # ---- Part B: real farmer field photos ----
    field_dir = PROJECT_ROOT / args.field_dir
    manifest = field_dir / "manifest.csv"
    part_b = {"n": 0, "note": "manifest.csv not found — no real field photos"}
    per_class, mistakes = {}, []
    if manifest.exists():
        import csv

        field_items = []
        with open(manifest) as f:
            for row in csv.DictReader(f):
                p = field_dir / Path(row["image_file"]).name
                if p.exists():
                    field_items.append((Image.open(p).convert("RGB"), label_to_idx[row["label"]], row["label"], p.name))
        print(f"Part B: {len(field_items)} real field photos")
        y_true, y_pred = [], []
        for i in range(0, len(field_items), 32):
            chunk = field_items[i : i + 32]
            probs = batch_predict(model, [im for im, _, _, _ in chunk])
            for (im, t, name, fname), p in zip(chunk, probs):
                pred = int(np.argmax(p))
                y_true.append(t)
                y_pred.append(pred)
                per_class.setdefault(name, {"n": 0, "correct": 0})
                per_class[name]["n"] += 1
                if pred == t:
                    per_class[name]["correct"] += 1
                else:
                    mistakes.append({
                        "file": fname, "true": name,
                        "predicted": labels[pred],
                        "confidence": round(float(p[pred]), 3),
                    })
        from sklearn.metrics import accuracy_score, f1_score

        part_b = {
            "n": len(field_items),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "correct": int(sum(a == b for a, b in zip(y_true, y_pred))),
            "per_class": {
                k: {"n": v["n"], "correct": v["correct"],
                    "accuracy": round(v["correct"] / v["n"], 3)}
                for k, v in sorted(per_class.items())
            },
            "mistakes": mistakes,
            "source": "Rahul5505/Crop_Disease_Images (CC BY 4.0) — real farmer phone photos",
        }
        print(f"  real field photos  acc={part_b['accuracy']:.3f}  macroF1={part_b['macro_f1']:.3f}  ({part_b['correct']}/{part_b['n']})")
        for k, v in part_b["per_class"].items():
            print(f"    {k:<35} {v['correct']}/{v['n']}")

    report = {
        "model": "v3 (crop_disease_model.keras, 91.7% clean test accuracy)",
        "date": "2026-11-30",
        "part_a_synthetic_field_conditions": part_a,
        "part_b_real_field_photos": part_b,
        "notes": [
            "Part A reuses the same held-out test set as v1/v2/v3 (byte-identical).",
            "Part B photos are whole-plant field shots with cluttered backgrounds,",
            "unlike the lab-style training photos — expect lower accuracy; that is",
            "the honest out-of-distribution result, not a model bug.",
        ],
    }
    out_path = PROJECT_ROOT / args.out
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Report saved: {out_path}")


if __name__ == "__main__":
    main()

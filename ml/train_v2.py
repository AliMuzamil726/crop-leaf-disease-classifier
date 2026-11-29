"""Train v2 of the crop leaf disease classifier — the 90% accuracy push.

Changes vs the v1 baseline (81.8% test, 1,800 images, 5 epochs, frozen):
- 3.8x more training data: 4,800 train / 480 val, same held-out test set
  (264 images, byte-identical to v1) so test accuracy is comparable.
- Data augmentation (flip / rotation / zoom / brightness / contrast).
- Bigger head: Dense(256, relu) + Dropout.
- Phase 1: frozen MobileNetV2 base, up to 12 epochs, early stopping on val.
- Phase 2: unfreeze top 40 base layers, fine-tune at lr 1e-5, up to 8 epochs.
- No .cache() — the 4,800-image float32 cache (~2.9 GB) would not fit RAM.

Saves models/crop_disease_model_v2.keras + classification_report_v2.json +
training_history_v2.json. The v1 model is NOT touched.

Usage:
    python ml/train_v2.py [--epochs1 12] [--epochs2 8] [--batch 32]
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def build_model(n_classes, augment=True):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = inputs
    if augment:
        x = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.15),
            tf.keras.layers.RandomZoom(0.15),
            tf.keras.layers.RandomBrightness(0.2),
            tf.keras.layers.RandomContrast(0.1),
        ], name="augmentation")(x)
    # MobileNetV2 preprocess_input == x / 127.5 - 1. Use Rescaling (serializes
    # cleanly); a Lambda(preprocess_input) cannot be re-loaded from disk.
    x = tf.keras.layers.Rescaling(scale=1 / 127.5, offset=-1, name="preprocess")(x)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False,
        weights="imagenet", pooling="avg",
    )
    base.trainable = False
    x = base(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name="crop_disease_v2")
    return model, base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs1", type=int, default=12)
    parser.add_argument("--epochs2", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--subset", type=str, default="data/subset_v2")
    args = parser.parse_args()

    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import classification_report

    subset = PROJECT_ROOT / args.subset
    labels = json.loads((PROJECT_ROOT / "ml" / "labels.json").read_text())
    n_classes = len(labels)
    print(f"Classes: {n_classes}, subset: {subset}")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        subset / "train", labels="inferred", label_mode="categorical",
        image_size=(224, 224), batch_size=args.batch, shuffle=True, seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        subset / "val", labels="inferred", label_mode="categorical",
        image_size=(224, 224), batch_size=args.batch, shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        subset / "test", labels="inferred", label_mode="categorical",
        image_size=(224, 224), batch_size=args.batch, shuffle=False,
    )
    assert train_ds.class_names == labels, "label order mismatch"
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    model, base = build_model(n_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy", metrics=["accuracy"],
    )
    model.summary()

    es1 = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=4, restore_best_weights=True, verbose=1)
    print("=== Phase 1: frozen base ===")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs1,
                   callbacks=[es1])
    val1 = max(h1.history["val_accuracy"])
    print(f"Phase 1 best val accuracy: {val1:.4f} "
          f"(after {len(h1.history['val_accuracy'])} epochs)")

    # Phase 2: fine-tune top layers of the base at a low learning rate.
    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False
    n_trainable = sum(1 for l in base.layers if l.trainable)
    print(f"=== Phase 2: fine-tune top {n_trainable} base layers, lr 1e-5 ===")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy", metrics=["accuracy"],
    )
    es2 = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs2,
                   callbacks=[es2])
    val2 = max(h2.history["val_accuracy"])
    print(f"Phase 2 best val accuracy: {val2:.4f} "
          f"(after {len(h2.history['val_accuracy'])} epochs)")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "crop_disease_model_v2.keras"
    model.save(model_path)
    print(f"Model saved -> {model_path}")

    # Final evaluation on the held-out test set (same 264 images as v1).
    y_true, y_pred = [], []
    for x, y in test_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
        y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
    report = classification_report(
        y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    acc = report["accuracy"]
    (MODELS_DIR / "classification_report_v2.json").write_text(
        json.dumps(report, indent=2))
    hist = {"phase1": {k: [float(v) for v in vals] for k, vals in h1.history.items()},
            "phase2": {k: [float(v) for v in vals] for k, vals in h2.history.items()}}
    (MODELS_DIR / "training_history_v2.json").write_text(json.dumps(hist, indent=2))
    print(f"V2 TEST ACCURACY: {acc:.4f} (v1 baseline was 0.8182 on the same test set)")
    for name in labels:
        r = report[name]
        print(f"  {name}: P {r['precision']:.2f} R {r['recall']:.2f} F1 {r['f1-score']:.2f}")


if __name__ == "__main__":
    main()

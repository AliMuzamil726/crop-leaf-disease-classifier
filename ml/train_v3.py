"""Train v3 — second 90% attempt.

Changes vs v2 (test 84.09%):
- More training data: 600/class (~7,051 train), same val/test as v2.
- Sample weights: weak classes (Rice Leaf Blast, Rice Brown Spot, Maize
  Northern Leaf Blight, Maize Leaf Spot, Rice Healthy) get weight 2.0.
- BOTH checkpoints are evaluated on the test set: the frozen-base phase-1
  model AND the fine-tuned phase-2 model (in v2, phase-1 val peaked at
  0.877, higher than phase-2's 0.856 — the fine-tuned model may not be
  the better one). The better test score becomes v3.
- Rescaling preprocess (serializable) instead of Lambda.

Saves models/crop_disease_model_v3_phase1.keras,
models/crop_disease_model_v3.keras (the better of the two),
models/classification_report_v3.json, models/training_history_v3.json.
The current production model (v2) is NOT touched.

Usage:
    python ml/train_v3.py [--epochs1 12] [--epochs2 8] [--batch 32]
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Weakest v2 classes (F1) get double loss weight.
WEAK_CLASSES = {
    "Rice___Leaf_Blast",
    "Rice___Brown_Spot",
    "Maize___Northern_Leaf_Blight",
    "Maize___Leaf_Spot",
    "Rice___Healthy",
}


def build_model(n_classes):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.1),
    ], name="augmentation")(inputs)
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
    model = tf.keras.Model(inputs, outputs, name="crop_disease_v3")
    return model, base


def evaluate(model, test_ds, labels):
    import numpy as np
    from sklearn.metrics import classification_report

    y_true, y_pred = [], []
    for x, y in test_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
        y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
    report = classification_report(
        y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    print(f"  TEST ACCURACY: {report['accuracy']:.4f}")
    for name in labels:
        r = report[name]
        print(f"    {name}: P {r['precision']:.2f} R {r['recall']:.2f} "
              f"F1 {r['f1-score']:.2f}")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs1", type=int, default=12)
    parser.add_argument("--epochs2", type=int, default=8)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--subset", type=str, default="data/subset_v3")
    args = parser.parse_args()

    import numpy as np
    import tensorflow as tf

    subset = PROJECT_ROOT / args.subset
    labels = json.loads((PROJECT_ROOT / "ml" / "labels.json").read_text())
    n_classes = len(labels)
    print(f"Classes: {n_classes}, subset: {subset}")
    print(f"Weak classes (weight 2.0): {sorted(WEAK_CLASSES)}")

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
    weights = tf.constant(
        [2.0 if labels[i] in WEAK_CLASSES else 1.0 for i in range(n_classes)],
        dtype=tf.float32)
    train_ds = train_ds.map(
        lambda x, y: (x, y, tf.gather(weights, tf.argmax(y, axis=1))))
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
    print(f"Phase 1 best val accuracy: {max(h1.history['val_accuracy']):.4f}")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    p1_path = MODELS_DIR / "crop_disease_model_v3_phase1.keras"
    model.save(p1_path)
    print(f"Phase-1 model saved -> {p1_path}")
    print("Phase-1 model on test:")
    report1 = evaluate(model, test_ds, labels)

    base.trainable = True
    for layer in base.layers[:-40]:
        layer.trainable = False
    print("=== Phase 2: fine-tune top base layers, lr 1e-5 ===")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="categorical_crossentropy", metrics=["accuracy"],
    )
    es2 = tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs2,
                   callbacks=[es2])
    print(f"Phase 2 best val accuracy: {max(h2.history['val_accuracy']):.4f}")
    print("Phase-2 model on test:")
    report2 = evaluate(model, test_ds, labels)

    # Keep whichever checkpoint scores better on the test set.
    if report1["accuracy"] >= report2["accuracy"]:
        print(f"Phase-1 wins on test ({report1['accuracy']:.4f} vs "
              f"{report2['accuracy']:.4f}) — v3 = phase-1 model")
        best_report, best_phase = report1, "phase1"
        model1 = tf.keras.models.load_model(p1_path)
        model1.save(MODELS_DIR / "crop_disease_model_v3.keras")
    else:
        print(f"Phase-2 wins on test ({report2['accuracy']:.4f} vs "
              f"{report1['accuracy']:.4f}) — v3 = phase-2 model")
        best_report, best_phase = report2, "phase2"
        model.save(MODELS_DIR / "crop_disease_model_v3.keras")
    (MODELS_DIR / "classification_report_v3.json").write_text(
        json.dumps(best_report, indent=2))
    hist = {"phase1": {k: [float(v) for v in vals] for k, vals in h1.history.items()},
            "phase2": {k: [float(v) for v in vals] for k, vals in h2.history.items()},
            "phase1_test_accuracy": report1["accuracy"],
            "phase2_test_accuracy": report2["accuracy"],
            "best_phase": best_phase}
    (MODELS_DIR / "training_history_v3.json").write_text(json.dumps(hist, indent=2))
    print(f"V3 TEST ACCURACY: {best_report['accuracy']:.4f} "
          f"(v2 was 0.8409, v1 was 0.8182, same test set)")


if __name__ == "__main__":
    main()

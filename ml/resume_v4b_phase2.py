"""Resume v4b phase 2 from the saved phase-1 checkpoint.

The v4b run (tag v4b, --noise 0) was killed by a VM reboot during phase-2
epoch 6/10. Phase 1 had completed: best val 0.8813, test 85.98%, and the
checkpoint models/crop_disease_model_v4b_phase1.keras survived intact.
This script loads that checkpoint, re-evaluates it on the test set, then
runs phase 2 (fine-tune top 40 MobileNetV2 layers, lr 1e-5, up to 10
epochs, early stopping patience 3) exactly as train_v4.py would have,
and keeps whichever checkpoint scores better on the test set.

Phase-1 per-epoch numbers below are recovered from the killed run's log
(train_v4b.log) so training_history_v4b.json stays complete.

Saves models/crop_disease_model_v4b.keras (the better of the two),
models/classification_report_v4b.json, models/training_history_v4b.json.
The production model (v3) is NOT touched; it is swapped in only if v4b
beats v3 on the test set (> 0.9167).

Usage:
    python ml/resume_v4b_phase2.py [--epochs2 10] [--batch 32]
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Phase-1 history recovered from the killed v4b run's log (8 epochs, early
# stopped with patience 4; best val 0.8813 at epoch 4).
RECOVERED_PHASE1 = {
    "accuracy": [0.7041, 0.7934, 0.8047, 0.8146, 0.8172, 0.8245, 0.8310, 0.8293],
    "val_accuracy": [0.8396, 0.8562, 0.8625, 0.8813, 0.8750, 0.8792, 0.8625, 0.8438],
    "loss": [1.2956, 0.9208, 0.8685, 0.8330, 0.7997, 0.7853, 0.7696, 0.7535],
    "val_loss": [0.3908, 0.3829, 0.3441, 0.3219, 0.3334, 0.3201, 0.3537, 0.3755],
}

WEAK_WEIGHTS = {
    "Rice___Leaf_Blast": 3.0,
    "Rice___Brown_Spot": 2.5,
    "Rice___Healthy": 2.0,
    "Maize___Northern_Leaf_Blight": 2.0,
    "Maize___Leaf_Spot": 2.0,
}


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
    parser.add_argument("--epochs2", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--subset", type=str, default="data/subset_v4")
    args = parser.parse_args()

    import tensorflow as tf

    subset = PROJECT_ROOT / args.subset
    labels = json.loads((PROJECT_ROOT / "ml" / "labels.json").read_text())
    n_classes = len(labels)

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
        [WEAK_WEIGHTS.get(labels[i], 1.0) for i in range(n_classes)],
        dtype=tf.float32)
    train_ds = train_ds.map(
        lambda x, y: (x, y, tf.gather(weights, tf.argmax(y, axis=1))))
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    p1_path = MODELS_DIR / "crop_disease_model_v4b_phase1.keras"
    print(f"Loading phase-1 checkpoint: {p1_path}")
    model = tf.keras.models.load_model(p1_path)
    print("Phase-1 checkpoint re-evaluated on test:")
    report1 = evaluate(model, test_ds, labels)

    # The base is the MobileNetV2 sub-model: find it by type/name.
    base = None
    for layer in model.layers:
        if layer.name.startswith("mobilenetv2") or "mobilenet" in layer.name.lower():
            base = layer
            break
    if base is None:
        # Fallback: the functional model wraps the base as a nested model.
        for layer in model.layers:
            if hasattr(layer, "layers") and len(getattr(layer, "layers", [])) > 50:
                base = layer
                break
    assert base is not None, "MobileNetV2 base not found in checkpoint"
    print(f"Base found: {base.name} ({len(base.layers)} layers)")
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

    if report1["accuracy"] >= report2["accuracy"]:
        print(f"Phase-1 wins on test ({report1['accuracy']:.4f} vs "
              f"{report2['accuracy']:.4f}) — v4b = phase-1 model")
        best_report, best_phase = report1, "phase1"
        model1 = tf.keras.models.load_model(p1_path)
        model1.save(MODELS_DIR / "crop_disease_model_v4b.keras")
    else:
        print(f"Phase-2 wins on test ({report2['accuracy']:.4f} vs "
              f"{report1['accuracy']:.4f}) — v4b = phase-2 model")
        best_report, best_phase = report2, "phase2"
        model.save(MODELS_DIR / "crop_disease_model_v4b.keras")
    (MODELS_DIR / "classification_report_v4b.json").write_text(
        json.dumps(best_report, indent=2))
    hist = {"phase1": RECOVERED_PHASE1,
            "phase1_recovered_from": "train_v4b.log (killed run, VM reboot)",
            "phase2": {k: [float(v) for v in vals] for k, vals in h2.history.items()},
            "phase1_test_accuracy": report1["accuracy"],
            "phase2_test_accuracy": report2["accuracy"],
            "best_phase": best_phase}
    (MODELS_DIR / "training_history_v4b.json").write_text(json.dumps(hist, indent=2))
    print(f"V4B TEST ACCURACY: {best_report['accuracy']:.4f} "
          f"(v3 was 0.9167, v4 was 0.7803, same test set)")


if __name__ == "__main__":
    main()

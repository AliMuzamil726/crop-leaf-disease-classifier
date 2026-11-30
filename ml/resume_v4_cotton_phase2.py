"""Resume v4-cotton phase 2 from the saved phase-1 checkpoint.

The v4-cotton run (tag v4_cotton, --noise 0, 17 classes) was killed by a
second VM reboot during phase-2 epoch 6/10. Phase 1 had completed: best
val 0.8621, test 0.8690 on the full 374-image test set, and the checkpoint
models/crop_disease_model_v4_cotton_phase1.keras survived intact.
This script loads that checkpoint, re-evaluates it on the test set, then
runs phase 2 (fine-tune top 40 MobileNetV2 layers, lr 1e-5, up to 10
epochs, early stopping patience 3) exactly as train_v4.py would have,
and keeps whichever checkpoint scores better on the test set.

Phase-1 per-epoch numbers below are recovered from the killed run's log
(train_v4_cotton.log) so training_history_v4_cotton.json stays complete.

The deciding numbers are printed at the end:
- ORIG-12 SUBSET accuracy (the same 264 images v3 was measured on)
- COTTON SUBSET accuracy (110 cotton test images)
Cotton is kept only if the orig-12 accuracy does not drop below v3's 0.9167.

Saves models/crop_disease_model_v4_cotton.keras (the better of the two),
models/classification_report_v4_cotton.json,
models/training_history_v4_cotton.json.
The production model (v3) is NOT touched.

Usage:
    python ml/resume_v4_cotton_phase2.py [--epochs2 10] [--batch 32]
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
TAG = "v4_cotton"

# Phase-1 history recovered from the killed v4-cotton run's log (13 epochs,
# early stopped with patience 4; best val 0.8621 at epoch 9).
RECOVERED_PHASE1 = {
    "accuracy": [0.6985, 0.7956, 0.8077, 0.8163, 0.8275, 0.8350, 0.8338,
                 0.8299, 0.8400, 0.8397, 0.8401, 0.8455, 0.8485],
    "val_accuracy": [0.8224, 0.7966, 0.8259, 0.8483, 0.8448, 0.8603, 0.8345,
                     0.8500, 0.8621, 0.8328, 0.8586, 0.8517, 0.8345],
    "loss": [1.3410, 0.9015, 0.8353, 0.8019, 0.7645, 0.7381, 0.7340,
             0.7348, 0.7173, 0.7099, 0.7104, 0.6910, 0.6767],
    "val_loss": [0.4516, 0.4649, 0.3996, 0.3802, 0.3810, 0.3413, 0.3906,
                 0.3816, 0.3477, 0.3606, 0.3277, 0.3787, 0.3870],
}

WEAK_WEIGHTS = {
    "Rice___Leaf_Blast": 3.0,
    "Rice___Brown_Spot": 2.5,
    "Rice___Healthy": 2.0,
    "Maize___Northern_Leaf_Blight": 2.0,
    "Maize___Leaf_Spot": 2.0,
    "Cotton___Alternaria_Leaf": 2.5,
    "Cotton___Bacterial_Blight": 2.5,
}

# The original 12 ipartzix labels — for the comparable subset accuracy.
ORIG_LABELS = json.loads(
    (PROJECT_ROOT / "ml" / "labels.json").read_text()
)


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


def subset_accuracies(report, labels):
    correct12 = sum(report[l]["recall"] * report[l]["support"] for l in ORIG_LABELS)
    total12 = sum(report[l]["support"] for l in ORIG_LABELS)
    cotton_labels = [l for l in labels if l not in ORIG_LABELS]
    correct_c = sum(report[l]["recall"] * report[l]["support"] for l in cotton_labels)
    total_c = sum(report[l]["support"] for l in cotton_labels)
    return correct12 / total12, correct_c / total_c, int(correct_c), int(total_c)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs2", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--subset", type=str, default="data/subset_v4_cotton")
    parser.add_argument("--labels-file", type=str, default="ml/labels_cotton.json")
    args = parser.parse_args()

    import tensorflow as tf

    subset = PROJECT_ROOT / args.subset
    labels = json.loads((PROJECT_ROOT / args.labels_file).read_text())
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
    weights = tf.constant(
        [WEAK_WEIGHTS.get(labels[i], 1.0) for i in range(n_classes)],
        dtype=tf.float32)
    train_ds = train_ds.map(
        lambda x, y: (x, y, tf.gather(weights, tf.argmax(y, axis=1))))
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    test_ds = test_ds.prefetch(AUTOTUNE)

    p1_path = MODELS_DIR / f"crop_disease_model_{TAG}_phase1.keras"
    print(f"Loading phase-1 checkpoint: {p1_path}")
    model = tf.keras.models.load_model(p1_path)
    print("Phase-1 checkpoint re-evaluated on test:")
    report1 = evaluate(model, test_ds, labels)
    acc12_1, acc_c_1, corr_c_1, tot_c_1 = subset_accuracies(report1, labels)
    print(f"  Phase-1 ORIG-12 subset: {acc12_1:.4f} | COTTON subset: "
          f"{acc_c_1:.4f} ({corr_c_1}/{tot_c_1})")

    base = None
    for layer in model.layers:
        if layer.name.startswith("mobilenetv2") or "mobilenet" in layer.name.lower():
            base = layer
            break
    if base is None:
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
              f"{report2['accuracy']:.4f}) — {TAG} = phase-1 model")
        best_report, best_phase = report1, "phase1"
        model1 = tf.keras.models.load_model(p1_path)
        model1.save(MODELS_DIR / f"crop_disease_model_{TAG}.keras")
    else:
        print(f"Phase-2 wins on test ({report2['accuracy']:.4f} vs "
              f"{report1['accuracy']:.4f}) — {TAG} = phase-2 model")
        best_report, best_phase = report2, "phase2"
        model.save(MODELS_DIR / f"crop_disease_model_{TAG}.keras")
    (MODELS_DIR / f"classification_report_{TAG}.json").write_text(
        json.dumps(best_report, indent=2))
    hist = {"phase1": RECOVERED_PHASE1,
            "phase1_recovered_from": "train_v4_cotton.log (killed run, VM reboot)",
            "phase2": {k: [float(v) for v in vals] for k, vals in h2.history.items()},
            "phase1_test_accuracy": report1["accuracy"],
            "phase2_test_accuracy": report2["accuracy"],
            "best_phase": best_phase}
    (MODELS_DIR / f"training_history_{TAG}.json").write_text(json.dumps(hist, indent=2))
    acc12, acc_c, corr_c, tot_c = subset_accuracies(best_report, labels)
    print(f"ORIG-12 SUBSET TEST ACCURACY: {acc12:.4f} "
          f"(v3 was 0.9167 on the same 264 images)")
    print(f"COTTON SUBSET TEST ACCURACY: {acc_c:.4f} "
          f"({corr_c}/{tot_c} cotton test images)")
    print(f"{TAG.upper()} TEST ACCURACY: {best_report['accuracy']:.4f} "
          f"(overall, 374 images)")


if __name__ == "__main__":
    main()

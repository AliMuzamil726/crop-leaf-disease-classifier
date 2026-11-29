"""Train the crop leaf disease classifier.

Transfer learning with MobileNetV2 (ImageNet weights, frozen base),
input 224x224, on the capped PlantVillage subset prepared by
ml/prepare_data.py. Saves the model + training report.

Usage:
    python ml/train.py [--epochs 5] [--batch 32] [--subset data/subset]
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--subset", type=str, default="data/subset")
    parser.add_argument("--lr", type=float, default=1e-3)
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
    class_names = train_ds.class_names
    assert class_names == labels, f"label order mismatch: {class_names[:3]} vs {labels[:3]}"

    preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.map(lambda x, y: (preprocess(x), y)).cache().prefetch(AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (preprocess(x), y)).cache().prefetch(AUTOTUNE)
    test_ds = test_ds.map(lambda x, y: (preprocess(x), y)).cache().prefetch(AUTOTUNE)

    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False,
        weights="imagenet", pooling="avg",
    )
    base.trainable = False
    model = tf.keras.Sequential([
        base,
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
        loss="categorical_crossentropy", metrics=["accuracy"],
    )
    model.summary()

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "crop_disease_model.keras"
    model.save(model_path)
    print(f"Model saved -> {model_path}")

    # Evaluation on held-out test split
    y_true, y_pred = [], []
    for x, y in test_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
        y_pred.extend(np.argmax(model.predict(x, verbose=0), axis=1))
    report = classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    acc = report["accuracy"]
    (MODELS_DIR / "classification_report.json").write_text(json.dumps(report, indent=2))
    (MODELS_DIR / "training_history.json").write_text(json.dumps(
        {k: [float(v) for v in vals] for k, vals in history.history.items()}, indent=2))
    print(f"Test accuracy: {acc:.4f}")
    print(f"Train images/epoch: see history; model: MobileNetV2 frozen base, "
          f"{args.epochs} epochs, batch {args.batch}")


if __name__ == "__main__":
    main()

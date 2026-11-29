"""Fix the v2 model file so it loads with a plain load_model().

The v2 model was saved with a Lambda(preprocess_input) layer, which Keras 3
cannot deserialize (the function is not registered). Rebuild the identical
architecture with a Rescaling layer instead — MobileNetV2 preprocess_input
is exactly x/127.5 - 1 — transfer the trained weights, re-save, and verify
the test accuracy is unchanged (must stay 0.8409 on the same test set).

Usage:
    python ml/fix_v2_model.py
"""
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def build_clean(n_classes):
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.1),
    ], name="augmentation")(inputs)
    # MobileNetV2 preprocess_input == x / 127.5 - 1 (serializable layer)
    x = tf.keras.layers.Rescaling(scale=1 / 127.5, offset=-1, name="preprocess")(x)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3), include_top=False,
        weights=None, pooling="avg",
    )
    x = base(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="crop_disease_v2")


def main():
    import numpy as np
    import tensorflow as tf
    from sklearn.metrics import classification_report

    labels = json.loads((PROJECT_ROOT / "ml" / "labels.json").read_text())
    src = MODELS_DIR / "crop_disease_model_v2.keras"
    old = tf.keras.models.load_model(
        src,
        custom_objects={"preprocess_input":
                        tf.keras.applications.mobilenet_v2.preprocess_input},
    )
    print(f"Loaded old v2 (custom_objects): {len(old.get_weights())} weight arrays")
    clean = build_clean(len(labels))
    clean.set_weights(old.get_weights())
    clean.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    clean.save(src)
    print(f"Re-saved clean v2 -> {src}")

    # Verify: plain load + test accuracy must be unchanged.
    reloaded = tf.keras.models.load_model(src)
    print("Plain load_model OK:", reloaded.name)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        PROJECT_ROOT / "data" / "subset_v2" / "test", labels="inferred",
        label_mode="categorical", image_size=(224, 224), batch_size=32,
        shuffle=False,
    )
    y_true, y_pred = [], []
    for x, y in test_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
        y_pred.extend(np.argmax(reloaded.predict(x, verbose=0), axis=1))
    report = classification_report(y_true, y_pred, target_names=labels,
                                   output_dict=True, zero_division=0)
    print(f"Clean v2 TEST ACCURACY: {report['accuracy']:.4f} (expect 0.8409)")
    (MODELS_DIR / "classification_report_v2.json").write_text(
        json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

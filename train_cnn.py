"""Step 3: MobileNetV2 deep-learning model that predicts the DR grade (0-4)."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             cohen_kappa_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from common import CLASS_NAMES, IMG_SIZE, MODEL_DIR, OUTPUT_DIR, list_split, read_image

layers = tf.keras.layers
SEED = 42
BATCH = 16


def load(paths):
    return np.array([read_image(p)[:, :, ::-1] for p in paths], dtype=np.float32)  # RGB


def build_model(weights):
    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=weights)
    backbone.trainable = False

    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3))
    x = tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=SEED),
        layers.RandomRotation(0.1, seed=SEED),
        layers.RandomZoom(0.1, seed=SEED),
    ], name="augment")(inputs)
    x = layers.Rescaling(1 / 127.5, offset=-1, name="scale")(x)  # MobileNetV2 wants -1..1
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D(name="pool")(x)
    x = layers.Dropout(0.4, name="drop")(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax", name="head")(x)
    return tf.keras.Model(inputs, outputs), backbone


def fit(model, lr, epochs, train, val, class_weight):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)
    return model.fit(train, validation_data=val, epochs=epochs,
                     class_weight=class_weight, callbacks=[stop], verbose=2).history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fine-epochs", type=int, default=15)
    parser.add_argument("--weights", default="imagenet",
                        help="'imagenet', a weights .h5 file, or 'none' (code test only)")
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)

    paths, grades = list_split("train")
    test_paths, test_grades = list_split("test")
    tr_p, val_p, tr_y, val_y = train_test_split(
        paths, grades, test_size=0.2, stratify=grades, random_state=SEED)

    print("Loading images...")
    train = tf.data.Dataset.from_tensor_slices((load(tr_p), tr_y)) \
        .shuffle(len(tr_y), seed=SEED).batch(BATCH)
    val = tf.data.Dataset.from_tensor_slices((load(val_p), val_y)).batch(BATCH)

    present = np.unique(tr_y)
    class_weight = dict(zip(present.tolist(),
                            compute_class_weight("balanced", classes=present, y=tr_y).tolist()))

    model, backbone = build_model(None if args.weights == "none" else args.weights)

    print("\nPhase 1: training the new output layer")
    h1 = fit(model, 1e-3, args.epochs, train, val, class_weight)

    phase1_weights, phase1_loss = model.get_weights(), min(h1["val_loss"])

    print("\nPhase 2: fine-tuning the top of MobileNetV2")
    backbone.trainable = True
    for layer in backbone.layers[:100]:
        layer.trainable = False
    h2 = fit(model, 1e-5, args.fine_epochs, train, val, class_weight)

    if min(h2["val_loss"]) > phase1_loss:
        print("Fine-tuning did not help, keeping the phase 1 model.")
        model.set_weights(phase1_weights)

    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    model.save(MODEL_DIR / "cnn.keras")

    pred = model.predict(load(test_paths), batch_size=BATCH, verbose=0).argmax(1)
    labels = list(range(len(CLASS_NAMES)))
    text = (f"Test accuracy: {accuracy_score(test_grades, pred):.3f}\n"
            f"Quadratic weighted kappa: "
            f"{cohen_kappa_score(test_grades, pred, weights='quadratic', labels=labels):.3f}\n"
            f"Yes/No DR accuracy: {accuracy_score(test_grades > 0, pred > 0):.3f}\n\n"
            + classification_report(test_grades, pred, labels=labels,
                                    target_names=CLASS_NAMES, zero_division=0))
    print(text)
    (OUTPUT_DIR / "cnn_results.txt").write_text(text)

    ConfusionMatrixDisplay.from_predictions(
        test_grades, pred, labels=labels, display_labels=CLASS_NAMES,
        xticks_rotation=45, cmap="Blues")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ("loss", "accuracy")):
        ax.plot(h1[key] + h2[key], label="train")
        ax.plot(h1["val_" + key] + h2["val_" + key], label="validation")
        ax.set(title=key, xlabel="epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_curves.png", dpi=150)
    print(f"Saved model to {MODEL_DIR} and results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

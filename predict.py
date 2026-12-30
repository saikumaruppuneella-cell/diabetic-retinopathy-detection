"""Step 4: grade one eye image and show where the model looked (Grad-CAM).

  python predict.py path/to/image.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from common import CLASS_NAMES, MODEL_DIR, OUTPUT_DIR, read_image, save_image


def grad_cam(model, rgb):
    x = model.get_layer("scale")(rgb[None].astype(np.float32))
    backbone = next(l for l in model.layers if l.name.startswith("mobilenet"))
    features = backbone(x, training=False)
    with tf.GradientTape() as tape:
        tape.watch(features)
        probs = model.get_layer("head")(model.get_layer("pool")(features))
        grade = int(tf.argmax(probs[0]))
        score = tf.math.log(probs[:, grade] + 1e-8)
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)
    return probs[0].numpy(), cv2.resize(cam, rgb.shape[1::-1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    args = parser.parse_args()
    model_path = MODEL_DIR / "cnn.keras"
    if not model_path.exists():
        raise SystemExit("No model yet. Run train_cnn.py first.")

    model = tf.keras.models.load_model(model_path)
    bgr = read_image(args.image)
    probs, cam = grad_cam(model, bgr[:, :, ::-1])

    print(f"Prediction: {CLASS_NAMES[probs.argmax()]} (grade {probs.argmax()})")
    for name, p in zip(CLASS_NAMES, probs):
        print(f"  {name:17s} {p:.1%}")

    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    OUTPUT_DIR.mkdir(exist_ok=True)
    out = OUTPUT_DIR / f"gradcam_{Path(args.image).stem}.png"
    save_image(out, np.hstack([bgr, cv2.addWeighted(bgr, 0.6, heat, 0.4, 0)]))
    print(f"Heatmap saved to {out}")


if __name__ == "__main__":
    main()

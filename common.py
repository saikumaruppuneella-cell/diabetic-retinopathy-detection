"""Settings and image helpers shared by all the scripts."""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
IMG_SIZE = 224


def crop_and_square(bgr, size):
    """Remove the black border around the retina, pad to a square, resize."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    ys, xs = np.where(gray > 10)
    if len(ys):
        bgr = bgr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = bgr.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    bgr = cv2.copyMakeBorder(bgr, top, side - h - top, left, side - w - left,
                             cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)


def load_bgr(path):
    """Like cv2.imread, but also works with non-English folder names on Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        data = np.array([], dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if bgr is None:
        raise SystemExit(f"Could not read image: {path}")
    return bgr


def save_image(path, bgr, params=()):
    ok, encoded = cv2.imencode(Path(path).suffix, bgr, list(params))
    if not ok:
        raise SystemExit(f"Could not save image: {path}")
    encoded.tofile(str(path))


def read_image(path, size=IMG_SIZE):
    return crop_and_square(load_bgr(path), size)


def list_split(split):
    """Return (paths, grades) for data/train or data/test."""
    paths, grades = [], []
    for grade in range(len(CLASS_NAMES)):
        for p in sorted((DATA_DIR / split / str(grade)).glob("*.jpg")):
            paths.append(p)
            grades.append(grade)
    if not paths:
        raise SystemExit(f"No images in {DATA_DIR / split}. Run prepare_data.py first.")
    return paths, np.array(grades)

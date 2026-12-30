"""Step 1: get the IDRiD images and sort them into data/train and data/test.

  python prepare_data.py                      # downloads from Hugging Face
  python prepare_data.py --idrid "PATH"       # uses the official IEEE DataPort folder
"""
import argparse
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from common import CLASS_NAMES, DATA_DIR, load_bgr, save_image

HF_DATASET = "amin-nejad/idrid-disease-grading"
# Published IDRiD image counts for grades 0-4, used as a sanity check.
EXPECTED = {"train": [134, 20, 136, 74, 49], "test": [34, 5, 32, 19, 13]}


def save(bgr, split, grade, name):
    """Save a copy no larger than 1024 px (keeps later steps fast)."""
    scale = 1024 / max(bgr.shape[:2])
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    folder = DATA_DIR / split / str(grade)
    folder.mkdir(parents=True, exist_ok=True)
    save_image(folder / f"{name}.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])


def grade_from_label(value, names):
    """Turn a dataset label into a grade 0-4."""
    if names is None:
        grade = int(value)
    else:
        match = re.match(r"\s*([0-4]|[a-e](?=_))", names[value])
        if not match:
            raise SystemExit(f"Unexpected label names {names}. Use the --idrid option instead.")
        grade = "01234abcde".index(match.group(1)) % 5
    if not 0 <= grade <= 4:
        raise SystemExit(f"Unexpected grade {grade}. Use the --idrid option instead.")
    return grade


def clear_old_data():
    """Delete only the folders this script creates, never anything else in data/."""
    for split in ("train", "test"):
        shutil.rmtree(DATA_DIR / split, ignore_errors=True)


def from_huggingface():
    from datasets import load_dataset

    dataset = load_dataset(HF_DATASET)
    clear_old_data()  # only after the download has worked
    for split in ("train", "test"):
        data = dataset[split]
        names = getattr(data.features["label"], "names", None)
        print(f"{split}: {len(data)} images, labels: {names}")
        for i, row in enumerate(data):
            rgb = np.array(row["image"].convert("RGB"))
            save(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), split,
                 grade_from_label(row["label"], names), f"{split}_{i:03d}")


def from_idrid_folder(root):
    """root is the unzipped 'B. Disease Grading' folder (or any parent of it)."""
    root = Path(root).resolve()
    if any(root.is_relative_to((DATA_DIR / s).resolve()) for s in ("train", "test")):
        raise SystemExit("Keep the IDRiD folder outside data/train and data/test.")
    found = {}
    # Check everything first, so a wrong path never destroys existing data.
    for split, word in (("train", "Training"), ("test", "Testing")):
        csvs = list(root.rglob(f"*Disease Grading_{word} Labels.csv"))
        images = {p.stem: p for p in root.rglob("*.jpg")
                  if word in p.parent.name and not p.name.startswith(".")}
        if not csvs or not images:
            raise SystemExit(f"Could not find the {word} labels/images under {root}")
        table = pd.read_csv(csvs[0])
        table.columns = [c.strip() for c in table.columns]
        table = table.dropna(subset=["Image name", "Retinopathy grade"])
        rows = [(n.strip(), int(g)) for n, g in
                zip(table["Image name"], table["Retinopathy grade"])]
        missing = [n for n, _ in rows if n not in images]
        if missing:
            raise SystemExit(f"{len(missing)} {word} images are missing, e.g. {missing[0]}")
        if any(not 0 <= g <= 4 for _, g in rows):
            raise SystemExit(f"Grades must be 0-4 in {csvs[0]}")
        found[split] = [(n, g, images[n]) for n, g in rows]

    clear_old_data()
    for split, rows in found.items():
        for name, grade, path in rows:
            save(load_bgr(path), split, grade, name)
        print(f"{split}: {len(rows)} images")


def report():
    for split in ("train", "test"):
        counts = [len(list((DATA_DIR / split / str(g)).glob("*.jpg")))
                  for g in range(len(CLASS_NAMES))]
        print(f"{split} images per grade 0-4: {counts}")
        if counts != EXPECTED[split]:
            print(f"  WARNING: the full IDRiD {split} set has {EXPECTED[split]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--idrid", help="path to the official IDRiD Disease Grading folder")
    args = parser.parse_args()
    from_idrid_folder(args.idrid) if args.idrid else from_huggingface()
    report()

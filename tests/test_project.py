"""Tests. Run with:  python -m pytest -q   (uses temporary folders, never your data)."""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import common  # noqa: E402
import prepare_data  # noqa: E402
import train_classical  # noqa: E402


def fake_eye(grade, rng):
    """A stand-in retina: more bright spots for a higher grade."""
    img = np.zeros((356, 536, 3), np.uint8)
    cv2.circle(img, (268, 178), 175, (30, 70, 160), -1)
    for _ in range(grade * 15):
        centre = (int(rng.integers(150, 385)), int(rng.integers(75, 280)))
        cv2.circle(img, centre, int(rng.integers(3, 8)), (40, 200, 230), -1)
    return img


def fake_idrid(root, train=10, test=3):
    rng = np.random.default_rng(0)
    (root / "gt").mkdir(parents=True)
    for word, folder, n in (("Training", "a. Training Set", train), ("Testing", "b. Testing Set", test)):
        (root / folder).mkdir()
        rows = []
        for grade in range(5):
            for i in range(n):
                name = f"IDRiD_{word}_{grade}_{i}"
                common.save_image(root / folder / f"{name}.jpg", fake_eye(grade, rng))
                rows.append((name, grade))
        pd.DataFrame(rows, columns=["Image name", "Retinopathy grade"]).to_csv(
            root / "gt" / f"IDRiD_Disease Grading_{word} Labels.csv", index=False)


def run(project, *args, ok=True):
    result = subprocess.run([sys.executable, *args], cwd=project, capture_output=True, text=True)
    assert (result.returncode == 0) == ok, result.stdout + result.stderr[-3000:]
    return result.stdout + result.stderr


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A copy of the project, in a folder with spaces and non-English letters."""
    base = tmp_path_factory.mktemp("work") / "my projéct తెలుగు"
    shutil.copytree(PROJECT, base, ignore=shutil.ignore_patterns(
        "data", "models", "outputs", ".venv", "__pycache__", ".git"))
    fake_idrid(base / "idrid raw")
    return base


# ---------- unit tests ----------
@pytest.mark.parametrize("shape", [(100, 300), (300, 100), (1, 1), (224, 224), (2848, 4288)])
def test_crop_and_square_any_shape(shape):
    img = np.full((*shape, 3), 120, np.uint8)
    assert common.crop_and_square(img, 224).shape == (224, 224, 3)


def test_all_black_image_does_not_crash():
    assert common.crop_and_square(np.zeros((50, 80, 3), np.uint8), 64).shape == (64, 64, 3)


def test_black_border_is_removed():
    img = np.zeros((200, 400, 3), np.uint8)
    img[50:150, 150:250] = 200
    assert common.crop_and_square(img, 100).min() > 150


@pytest.mark.parametrize("content", [None, b"", b"not an image"])
def test_bad_image_gives_clear_message(tmp_path, content):
    path = tmp_path / "bad.jpg"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SystemExit, match="Could not read image"):
        common.read_image(path)


def test_labels():
    names = ["0a_noDR", "1_mild", "2_mod", "3_sev", "4_pdr"]
    assert [prepare_data.grade_from_label(i, names) for i in range(5)] == [0, 1, 2, 3, 4]
    assert prepare_data.grade_from_label(3, None) == 3
    for value, bad in ((7, None), (0, ["healthy"])):
        with pytest.raises(SystemExit):
            prepare_data.grade_from_label(value, bad)


def test_features_are_stable_and_finite(tmp_path):
    path = tmp_path / "eye.jpg"
    common.save_image(path, fake_eye(2, np.random.default_rng(1)))
    a, b = train_classical.extract_features(path), train_classical.extract_features(path)
    assert a.ndim == 1 and np.isfinite(a).all() and np.array_equal(a, b)


# ---------- failure tests ----------
def test_scripts_fail_clearly_without_data_or_model(project):
    assert "Run prepare_data.py first" in run(project, "train_classical.py", ok=False)
    assert "Run train_cnn.py first" in run(project, "predict.py", "x.jpg", ok=False)


# ---------- end-to-end tests (these run in order) ----------
def test_prepare(project):
    run(project, "prepare_data.py", "--idrid", "idrid raw")
    assert len(list((project / "data").rglob("*.jpg"))) == 65


def test_wrong_path_keeps_existing_data(project):
    (project / "data" / "notes.txt").write_text("keep me")
    run(project, "prepare_data.py", "--idrid", "no such folder", ok=False)
    assert len(list((project / "data").rglob("*.jpg"))) == 65
    run(project, "prepare_data.py", "--idrid", "idrid raw")
    assert (project / "data" / "notes.txt").exists()


def test_classical(project):
    run(project, "train_classical.py")
    assert (project / "models" / "svm.joblib").exists()
    assert (project / "models" / "knn.joblib").exists()


def test_cnn_and_predict(project):
    run(project, "train_cnn.py", "--weights", "none", "--epochs", "2", "--fine-epochs", "1")
    image = next((project / "data" / "test" / "3").glob("*.jpg"))
    text = run(project, "predict.py", str(image))
    assert "Prediction:" in text
    percents = [float(l.split()[-1].rstrip("%")) for l in text.splitlines() if l.endswith("%")]
    assert len(percents) == 5 and abs(sum(percents) - 100) < 0.5
    assert list((project / "outputs").glob("gradcam_*.png"))

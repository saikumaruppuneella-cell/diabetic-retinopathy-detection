"""Step 2: SVM and KNN that answer "does this eye have retinopathy?" (yes/no)."""
import cv2
import joblib
import numpy as np
import pywt
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import MODEL_DIR, OUTPUT_DIR, list_split, read_image

GABOR_BANK = [cv2.getGaborKernel((31, 31), 4, theta, 10, 0.5, 0, ktype=cv2.CV_32F)
              for theta in np.arange(0, np.pi, np.pi / 8)]


def extract_features(path):
    """Histogram equalisation -> Haar wavelet -> Gabor filters -> summary numbers."""
    bgr = read_image(path, 512)
    green = bgr[:, :, 1]  # vessels and lesions show best in the green channel
    equ = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)

    features = []
    for band in pywt.wavedec2(equ.astype(np.float32), "haar", level=3)[1:]:
        for detail in band:
            features += [np.abs(detail).mean(), detail.std()]

    response = np.max([cv2.filter2D(equ, cv2.CV_32F, k - k.mean()) for k in GABOR_BANK], axis=0)
    features += list(np.percentile(response, [10, 25, 50, 75, 90, 99]))

    for channel in cv2.split(bgr):
        hist = cv2.calcHist([channel], [0], None, [16], [0, 256]).ravel()
        features += list(hist / hist.sum())
    return np.array(features, dtype=np.float32)


def load(split):
    paths, grades = list_split(split)
    print(f"Extracting features from {len(paths)} {split} images...")
    X = np.array([extract_features(p) for p in paths])
    return X, (grades > 0).astype(int)  # 0 = healthy, 1 = retinopathy


def main():
    X_train, y_train = load("train")
    X_test, y_test = load("test")
    MODEL_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)

    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    searches = {
        "SVM": GridSearchCV(
            make_pipeline(StandardScaler(), SVC(class_weight="balanced")),
            {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.001, 0.01]},
            cv=cv, scoring="balanced_accuracy"),
        "KNN": GridSearchCV(
            make_pipeline(StandardScaler(), KNeighborsClassifier()),
            {"kneighborsclassifier__n_neighbors": [3, 5, 7, 11, 15]},
            cv=cv, scoring="balanced_accuracy"),
    }

    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    lines = [f"Baseline (always guess the common class): "
             f"accuracy {accuracy_score(y_test, baseline.predict(X_test)):.3f}, "
             f"balanced accuracy 0.500"]

    for name, search in searches.items():
        search.fit(X_train, y_train)
        pred = search.predict(X_test)
        lines.append(
            f"\n{name}  best settings: {search.best_params_}\n"
            f"cross-validation balanced accuracy: {search.best_score_:.3f}\n"
            f"test accuracy: {accuracy_score(y_test, pred):.3f}   "
            f"test balanced accuracy: {balanced_accuracy_score(y_test, pred):.3f}\n"
            + classification_report(y_test, pred, labels=[0, 1],
                                    target_names=["No DR", "DR"], zero_division=0))
        joblib.dump(search.best_estimator_, MODEL_DIR / f"{name.lower()}.joblib")

    text = "\n".join(lines)
    print(text)
    (OUTPUT_DIR / "classical_results.txt").write_text(text)


if __name__ == "__main__":
    main()

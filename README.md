# Diabetic Retinopathy Detection

Diabetic retinopathy (DR) is eye damage caused by diabetes. This project detects it from
retinal (fundus) photographs, using the [IDRiD](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading)
dataset (CC BY 4.0).

| Part | What it does |
|---|---|
| `train_classical.py` | SVM and KNN: DR or no DR |
| `train_cnn.py` | MobileNetV2 transfer learning: grade 0-4 |
| `predict.py` | Grades one image and draws a Grad-CAM heatmap |

## Setup

Needs 64-bit Python 3.10, 3.11 or 3.12. No GPU required.

Windows (VS Code terminal):

    py -3.12 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt

macOS / Linux:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run

    python prepare_data.py
    python train_classical.py
    python train_cnn.py
    python predict.py data/test/<grade>/<image>.jpg

Results are written to `outputs/`.

## Tests

    pip install -r requirements-dev.txt
    python -m pytest -q

## Results

### SVM and KNN (DR or no DR)

```
Baseline (always guess the common class): accuracy 0.670, balanced accuracy 0.500

SVM  best settings: {'svc__C': 100, 'svc__gamma': 0.001}
cross-validation balanced accuracy: 0.809
test accuracy: 0.689   test balanced accuracy: 0.656
              precision    recall  f1-score   support

       No DR       0.53      0.56      0.54        34
          DR       0.78      0.75      0.76        69

    accuracy                           0.69       103
   macro avg       0.65      0.66      0.65       103
weighted avg       0.69      0.69      0.69       103


KNN  best settings: {'kneighborsclassifier__n_neighbors': 11}
cross-validation balanced accuracy: 0.756
test accuracy: 0.660   test balanced accuracy: 0.552
              precision    recall  f1-score   support

       No DR       0.47      0.24      0.31        34
          DR       0.70      0.87      0.77        69

    accuracy                           0.66       103
   macro avg       0.58      0.55      0.54       103
weighted avg       0.62      0.66      0.62       103
```

### MobileNetV2 (grade 0-4)

```
Test accuracy: 0.456
Quadratic weighted kappa: 0.538
Yes/No DR accuracy: 0.767

                  precision    recall  f1-score   support

           No DR       0.69      0.53      0.60        34
            Mild       0.33      0.20      0.25         5
        Moderate       0.41      0.62      0.49        32
          Severe       0.33      0.32      0.32        19
Proliferative DR       0.29      0.15      0.20        13

        accuracy                           0.46       103
       macro avg       0.41      0.36      0.37       103
    weighted avg       0.47      0.46      0.45       103
```

![Confusion matrix](outputs/confusion_matrix.png)

![Training curves](outputs/training_curves.png)

## Limitations

The dataset is small and some grades have very few examples. This is a student project,
not a medical diagnostic tool.

## Credits

Based on the Diabetic Retinopathy Detection project by Arshad G, Rohan S,
Siddharth Kumar Iyer and Prakkash Manohar. This version rewrites it as runnable scripts,
switches to the IDRiD dataset, and evaluates on a held-out test set.

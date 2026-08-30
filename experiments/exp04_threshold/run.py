"""
experiments/exp04_threshold/run.py
Requirement 14/28: Confidence Threshold Analysis on the binary classifier's
predicted probability of "defective", using the TEST split.
"""
import os
import sys
import json
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from app.vision.features import extract_features
from app.vision.classifier import DefectClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
OUT_DIR = os.path.dirname(__file__)


def load_test():
    img_dir = os.path.join(DATA_ROOT, "test", "images")
    X, y = [], []
    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            X.append(extract_features(img))
            y.append(0 if cls == "normal" else 1)  # 1 = defective
    return np.stack(X), np.array(y)


def main():
    clf = DefectClassifier.load()
    X_test, y_test = load_test()

    classes = list(clf.binary_model.classes_)
    defective_idx = classes.index("defective")
    proba_defective = clf.binary_model.predict_proba(X_test)[:, defective_idx]

    results = {}
    for t in [0.30, 0.50, 0.70, 0.90]:
        preds = (proba_defective >= t).astype(int)
        precision = precision_score(y_test, preds, zero_division=0)
        recall = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        false_accepts = int(((preds == 0) & (y_test == 1)).sum())   # defective passed as normal
        false_rejects = int(((preds == 1) & (y_test == 0)).sum())   # normal rejected as defective
        results[str(t)] = {
            "precision": precision, "recall": recall, "f1": f1,
            "false_accepts": false_accepts, "false_rejects": false_rejects,
        }
        print(f"t={t:.2f}  P={precision:.3f} R={recall:.3f} F1={f1:.3f}  FalseAccepts={false_accepts} FalseRejects={false_rejects}")

    best_f1_t = max(results, key=lambda k: results[k]["f1"])
    results["best_f1_threshold"] = best_f1_t
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nBest-F1 threshold: {best_f1_t}")


if __name__ == "__main__":
    main()

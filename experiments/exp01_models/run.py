"""
experiments/exp01_models/run.py
Experiment 1: Baseline Architecture -- compares 3 classical model families
on the same HOG+LBP+color feature set (RandomForest, SVM, Logistic
Regression), each evaluated on the val split.
"""
import os
import sys
import json
import time
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from app.vision.features import extract_features
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
OUT_DIR = os.path.dirname(__file__)


def load_split(split):
    img_dir = os.path.join(DATA_ROOT, split, "images")
    X, y = [], []
    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            X.append(extract_features(img))
            y.append("normal" if cls == "normal" else "defective")
    return np.stack(X), np.array(y)


def main():
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=14, random_state=42, class_weight="balanced"),
        "SVM (RBF)": SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    }

    results = {}
    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_s = time.time() - t0
        t0 = time.time()
        preds = model.predict(X_val)
        infer_ms_per_img = (time.time() - t0) / len(X_val) * 1000
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, pos_label="defective")
        results[name] = {"val_accuracy": acc, "val_f1_defective": f1, "train_seconds": round(train_s, 2), "inference_ms_per_image": round(infer_ms_per_img, 3)}
        print(f"{name:20s} acc={acc:.4f} f1_defective={f1:.4f} train={train_s:.1f}s infer={infer_ms_per_img:.3f}ms/img")

    best = max(results, key=lambda k: results[k]["val_f1_defective"])
    results["conclusion"] = f"Selected {best} as production baseline (highest val F1 on the defective class, the priority metric for this application)."
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n" + results["conclusion"])


if __name__ == "__main__":
    main()

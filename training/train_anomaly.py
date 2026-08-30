"""
training/train_anomaly.py
Requirement 24: fit anomaly model using NORMAL samples only. Evaluated
against normal + all defect classes in evaluation/evaluate_anomaly.py.
"""
import os
import sys
import json
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.vision.anomaly import AnomalyDetector

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_normal_images(split):
    d = os.path.join(DATA_ROOT, split, "images", "normal")
    return [cv2.imread(os.path.join(d, f)) for f in sorted(os.listdir(d))]


def load_val_set():
    img_dir = os.path.join(DATA_ROOT, "val", "images")
    imgs, labels = [], []
    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for f in sorted(os.listdir(cls_dir)):
            imgs.append(cv2.imread(os.path.join(cls_dir, f)))
            labels.append(0 if cls == "normal" else 1)
    return imgs, labels


def main():
    train_normals = load_normal_images("train")
    print(f"Fitting anomaly model on {len(train_normals)} NORMAL-only train images...")

    model = AnomalyDetector()
    train_errors = model.fit(train_normals, n_components=30, threshold_std_k=3.0)

    val_imgs, val_labels = load_val_set()
    best_t, best_f1 = model.calibrate_threshold(val_imgs, val_labels)
    print(f"Calibrated threshold on val set: {best_t:.6g} (val F1={best_f1:.4f})")

    model.save(MODEL_DIR, "anomaly_v1")

    metrics = {
        "n_train_normal": len(train_normals),
        "n_components": model.pca.n_components_,
        "explained_variance_ratio_sum": float(model.pca.explained_variance_ratio_.sum()),
        "train_error_mean": model.train_scores_mean,
        "train_error_std": model.train_scores_std,
        "provisional_train_threshold_3sigma": model.train_scores_mean + 3 * model.train_scores_std,
        "calibrated_threshold_on_val": model.threshold,
        "val_f1_at_calibrated_threshold": best_f1,
    }
    with open(os.path.join(os.path.dirname(__file__), "..", "docs", "anomaly_train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

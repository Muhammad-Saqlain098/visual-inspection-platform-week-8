"""
experiments/exp03_resolution/run.py
Experiment 3: Image Resolution -- test at least 3 input resolutions for the
feature-extraction pipeline, measuring accuracy, inference speed, memory.
"""
import os
import sys
import json
import time
import tracemalloc
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import app.vision.features as features_mod
from app.vision.classifier import build_binary_model
from sklearn.metrics import accuracy_score, f1_score

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
OUT_DIR = os.path.dirname(__file__)


def load_split_at_resolution(split, size):
    features_mod.FEATURE_IMG_SIZE = size
    img_dir = os.path.join(DATA_ROOT, split, "images")
    X, y = [], []
    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            X.append(features_mod.extract_features(img))
            y.append("normal" if cls == "normal" else "defective")
    return np.stack(X), np.array(y)


def main():
    results = {}
    for size in [64, 128, 224]:
        t0 = time.time()
        X_train, y_train = load_split_at_resolution("train", size)
        X_val, y_val = load_split_at_resolution("val", size)
        feat_time_ms = (time.time() - t0) / (len(X_train) + len(X_val)) * 1000

        tracemalloc.start()
        model = build_binary_model()
        model.fit(X_train, y_train)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        t0 = time.time()
        preds = model.predict(X_val)
        infer_ms = (time.time() - t0) / len(X_val) * 1000

        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, pos_label="defective")
        results[f"{size}x{size}"] = {
            "val_accuracy": acc,
            "val_f1_defective": f1,
            "feature_extraction_ms_per_image": round(feat_time_ms, 3),
            "inference_ms_per_image": round(infer_ms, 3),
            "peak_train_memory_mb": round(peak / 1e6, 2),
            "feature_vector_length": X_train.shape[1],
        }
        print(f"{size:4d}x{size:<4d} acc={acc:.4f} f1={f1:.4f} feat={feat_time_ms:.3f}ms infer={infer_ms:.3f}ms mem={peak/1e6:.1f}MB dim={X_train.shape[1]}")

    features_mod.FEATURE_IMG_SIZE = 128  # restore project default
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

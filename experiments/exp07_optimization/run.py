"""
experiments/exp07_optimization/run.py
Requirement 52/Experiment 7: Model Optimization.
Before: classifier_v1 (production model, 300-tree multiclass RF on 128px features).
After: a pruned/quantized-equivalent config -- fewer trees, capped depth,
and float32->int8-style coarser feature binning is not meaningful for
sklearn trees, so the realistic optimization for a tree ensemble is
reducing n_estimators/max_depth (this is the tree-ensemble analogue of
pruning) and reducing feature resolution (64px instead of 128px). Compares
accuracy, latency, and serialized model size before vs after.
"""
import os
import sys
import json
import time
import cv2
import numpy as np
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import app.vision.features as features_mod
from app.vision.classifier import DefectClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "models")
OUT_DIR = os.path.dirname(__file__)


def load_split(split, size):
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


def model_size_bytes(model):
    path = "/tmp/_tmp_model_size_check.joblib"
    joblib.dump(model, path)
    size = os.path.getsize(path)
    os.remove(path)
    return size


def main():
    results = {}

    # BEFORE: production classifier_v1 config at 128px
    X_train, y_train = load_split("train", 128)
    X_val, y_val = load_split("val", 128)
    before = RandomForestClassifier(n_estimators=200, max_depth=14, random_state=42, class_weight="balanced")
    before.fit(X_train, y_train)
    t0 = time.time()
    preds = before.predict(X_val)
    before_latency = (time.time() - t0) / len(X_val) * 1000
    results["before"] = {
        "config": "200 trees, max_depth=14, 128px features",
        "val_accuracy": accuracy_score(y_val, preds),
        "val_f1_defective": f1_score(y_val, preds, pos_label="defective"),
        "inference_ms_per_image": round(before_latency, 4),
        "model_size_kb": round(model_size_bytes(before) / 1024, 1),
        "feature_dim": X_train.shape[1],
    }

    # AFTER: fewer trees, shallower depth, smaller feature resolution
    X_train_s, y_train_s = load_split("train", 64)
    X_val_s, y_val_s = load_split("val", 64)
    after = RandomForestClassifier(n_estimators=60, max_depth=8, random_state=42, class_weight="balanced")
    after.fit(X_train_s, y_train_s)
    t0 = time.time()
    preds_s = after.predict(X_val_s)
    after_latency = (time.time() - t0) / len(X_val_s) * 1000
    results["after"] = {
        "config": "60 trees, max_depth=8, 64px features",
        "val_accuracy": accuracy_score(y_val_s, preds_s),
        "val_f1_defective": f1_score(y_val_s, preds_s, pos_label="defective"),
        "inference_ms_per_image": round(after_latency, 4),
        "model_size_kb": round(model_size_bytes(after) / 1024, 1),
        "feature_dim": X_train_s.shape[1],
    }

    results["speedup_factor"] = round(before_latency / max(after_latency, 1e-6), 2)
    results["size_reduction_factor"] = round(results["before"]["model_size_kb"] / max(results["after"]["model_size_kb"], 1e-6), 2)
    results["accuracy_delta"] = round(results["after"]["val_accuracy"] - results["before"]["val_accuracy"], 4)

    features_mod.FEATURE_IMG_SIZE = 128
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"BEFORE: {results['before']}")
    print(f"AFTER:  {results['after']}")
    print(f"Speedup: {results['speedup_factor']}x  Size reduction: {results['size_reduction_factor']}x  Accuracy delta: {results['accuracy_delta']}")


if __name__ == "__main__":
    main()

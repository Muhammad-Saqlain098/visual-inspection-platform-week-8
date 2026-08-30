"""
experiments/exp02_augmentation/run.py
Experiment 2: Data Augmentation -- with vs without augmentation, same model.
"""
import os
import sys
import json
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from app.vision.features import extract_features
from app.vision.classifier import build_binary_model
from app.preprocessing.transforms import augment
from sklearn.metrics import accuracy_score, f1_score

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
OUT_DIR = os.path.dirname(__file__)


def load_split(split, augment_factor=1, seed=42):
    rng = np.random.RandomState(seed)
    img_dir = os.path.join(DATA_ROOT, split, "images")
    X, y = [], []
    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            variants = [img] + [augment(img, rng) for _ in range(augment_factor - 1)]
            for v in variants:
                X.append(extract_features(v))
                y.append("normal" if cls == "normal" else "defective")
    return np.stack(X), np.array(y)


def main():
    X_val, y_val = load_split("val")

    results = {}
    for label, factor in [("without_augmentation", 1), ("with_augmentation_x3", 3)]:
        X_train, y_train = load_split("train", augment_factor=factor)
        model = build_binary_model()
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, pos_label="defective")
        results[label] = {"train_size": len(X_train), "val_accuracy": acc, "val_f1_defective": f1}
        print(f"{label:25s} train_n={len(X_train):5d} acc={acc:.4f} f1_defective={f1:.4f}")

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

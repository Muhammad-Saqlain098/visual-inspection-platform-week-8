"""
training/train_classifier.py
Trains the binary (NORMAL/DEFECTIVE) and multiclass classifiers on the
train split, evaluates on val, and saves to models/.
"""
import os
import sys
import json
import time
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.vision.features import extract_features
from app.vision.classifier import DefectClassifier, build_binary_model, build_multiclass_model
from app.preprocessing.transforms import augment
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_split(split, augment_factor=1, seed=42):
    rng = np.random.RandomState(seed)
    img_dir = os.path.join(DATA_ROOT, split, "images")
    X, y_binary, y_multi = [], [], []
    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            variants = [img]
            for _ in range(augment_factor - 1):
                variants.append(augment(img, rng))
            for v in variants:
                X.append(extract_features(v))
                y_multi.append(cls)
                y_binary.append("normal" if cls == "normal" else "defective")
    return np.stack(X), np.array(y_binary), np.array(y_multi)


def main():
    t0 = time.time()
    print("Loading train split (with augmentation x3)...")
    X_train, yb_train, ym_train = load_split("train", augment_factor=3)
    print(f"  train features: {X_train.shape}")

    print("Loading val split (no augmentation)...")
    X_val, yb_val, ym_val = load_split("val", augment_factor=1)
    print(f"  val features: {X_val.shape}")

    binary_model = build_binary_model()
    binary_model.fit(X_train, yb_train)
    yb_pred = binary_model.predict(X_val)
    b_acc = accuracy_score(yb_val, yb_pred)
    b_p, b_r, b_f1, _ = precision_recall_fscore_support(yb_val, yb_pred, average="weighted", zero_division=0)
    # defective-class recall specifically (industrial priority -- catching defects matters most)
    dp, dr, df1, _ = precision_recall_fscore_support(yb_val, yb_pred, labels=["defective"], average="micro", zero_division=0)
    print(f"Binary classifier -- acc={b_acc:.4f} weighted_f1={b_f1:.4f} defective_recall={dr:.4f}")

    multi_model = build_multiclass_model()
    multi_model.fit(X_train, ym_train)
    ym_pred = multi_model.predict(X_val)
    m_acc = accuracy_score(ym_val, ym_pred)
    m_p, m_r, m_f1, _ = precision_recall_fscore_support(ym_val, ym_pred, average="weighted", zero_division=0)
    print(f"Multiclass classifier -- acc={m_acc:.4f} weighted_f1={m_f1:.4f}")

    clf = DefectClassifier(binary_model, multi_model)
    clf.save(MODEL_DIR, "classifier_v1")

    metrics = {
        "binary": {"accuracy": b_acc, "weighted_f1": b_f1, "defective_recall": dr},
        "multiclass": {"accuracy": m_acc, "weighted_f1": m_f1},
        "train_size": len(X_train),
        "val_size": len(X_val),
        "trained_seconds": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "docs"), exist_ok=True)
    with open(os.path.join(os.path.dirname(__file__), "..", "docs", "classifier_val_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Done in {metrics['trained_seconds']}s. Saved classifier_v1 to models/.")


if __name__ == "__main__":
    main()

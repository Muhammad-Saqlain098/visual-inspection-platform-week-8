"""
experiments/exp06_robustness/run.py
Requirement 44/Experiment 6: Robustness Testing.
Applies controlled degradations to the TEST set and measures F1 /
false-accept / false-reject degradation for the binary classifier.
"""
import os
import sys
import json
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from app.vision.features import extract_features
from app.vision.classifier import DefectClassifier
from sklearn.metrics import f1_score

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
OUT_DIR = os.path.dirname(__file__)


def load_test_raw():
    img_dir = os.path.join(DATA_ROOT, "test", "images")
    imgs, labels = [], []
    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            imgs.append(cv2.imread(os.path.join(cls_dir, fname)))
            labels.append(0 if cls == "normal" else 1)
    return imgs, np.array(labels)


def cond_normal(img, rng):
    return img


def cond_dark(img, rng):
    return np.clip(img.astype(np.float32) * 0.4, 0, 255).astype(np.uint8)


def cond_bright(img, rng):
    return np.clip(img.astype(np.float32) * 1.7 + 30, 0, 255).astype(np.uint8)


def cond_blur(img, rng):
    return cv2.GaussianBlur(img, (9, 9), 0)


def cond_noise(img, rng):
    noise = rng.normal(0, 30, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def cond_rotation(img, rng):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-25, 25), 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def cond_scale(img, rng):
    factor = rng.uniform(0.7, 0.9)
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * factor), int(h * factor)))
    return cv2.resize(small, (w, h))


CONDITIONS = {
    "Normal": cond_normal, "Dark": cond_dark, "Bright": cond_bright,
    "Blur": cond_blur, "Noise": cond_noise, "Rotation": cond_rotation, "Scale": cond_scale,
}


def main():
    rng = np.random.RandomState(42)
    imgs, labels = load_test_raw()
    clf = DefectClassifier.load()

    results = {}
    for name, fn in CONDITIONS.items():
        transformed = [fn(img, rng) for img in imgs]
        X = np.stack([extract_features(t) for t in transformed])
        proba = clf.binary_model.predict_proba(X)
        classes = list(clf.binary_model.classes_)
        defective_idx = classes.index("defective")
        preds = (proba[:, defective_idx] >= 0.5).astype(int)

        f1 = f1_score(labels, preds, zero_division=0)
        false_accepts = int(((preds == 0) & (labels == 1)).sum())
        false_rejects = int(((preds == 1) & (labels == 0)).sum())
        results[name] = {"f1": round(f1, 4), "false_accepts": false_accepts, "false_rejects": false_rejects}
        print(f"{name:10s} F1={f1:.4f}  FalseAccepts={false_accepts:3d}  FalseRejects={false_rejects:3d}")

    baseline_f1 = results["Normal"]["f1"]
    for name, v in results.items():
        v["f1_degradation_vs_normal"] = round(baseline_f1 - v["f1"], 4)

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

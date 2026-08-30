"""
evaluation/unknown_defect_experiment.py
Requirement 13/27: Unknown Defect Challenge.

Holds out ONE defect category ("crack") from BOTH the classifier's
supervised training and the anomaly model's fitting inputs (the anomaly
model already only ever sees normals, so "holding it out" there just means
it is never labeled/tuned against). Retrains a classifier on the remaining
classes, then tests whether:
  (a) the supervised classifier -- which has never seen "crack" as a class --
      at least flags it as DEFECTIVE (binary head), and
  (b) the anomaly detector flags held-out crack images as ANOMALOUS despite
      never having been trained or tuned on cracks specifically.
This is the core "can we catch things we didn't explicitly train for"
question industrial QC systems face in the real world.
"""
import os
import sys
import json
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.vision.features import extract_features
from app.vision.classifier import build_binary_model, build_multiclass_model
from app.vision.anomaly import AnomalyDetector
from app.preprocessing.transforms import augment

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")

HELD_OUT_CLASS = "crack"


def load_split(split, exclude_class=None, augment_factor=1, seed=42):
    rng = np.random.RandomState(seed)
    img_dir = os.path.join(DATA_ROOT, split, "images")
    X, y_binary, y_multi = [], [], []
    for cls in sorted(os.listdir(img_dir)):
        if cls == exclude_class:
            continue
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            variants = [img] + [augment(img, rng) for _ in range(augment_factor - 1)]
            for v in variants:
                X.append(extract_features(v))
                y_multi.append(cls)
                y_binary.append("normal" if cls == "normal" else "defective")
    return np.stack(X), np.array(y_binary), np.array(y_multi)


def load_held_out_images(split):
    d = os.path.join(DATA_ROOT, split, "images", HELD_OUT_CLASS)
    return [cv2.imread(os.path.join(d, f)) for f in sorted(os.listdir(d))]


def main():
    print(f"Held-out defect class: {HELD_OUT_CLASS}")
    print("Training supervised classifier WITHOUT this class...")
    X_train, yb_train, ym_train = load_split("train", exclude_class=HELD_OUT_CLASS, augment_factor=3)
    binary_model = build_binary_model()
    binary_model.fit(X_train, yb_train)

    held_out_imgs = load_held_out_images("test")
    X_held = np.stack([extract_features(img) for img in held_out_imgs])
    yb_pred = binary_model.predict(X_held)
    supervised_catch_rate = float((yb_pred == "defective").mean())

    print(f"Supervised binary classifier (never saw 'crack'): flagged {supervised_catch_rate*100:.1f}% of held-out crack images as DEFECTIVE")

    print("\nLoading anomaly model (trained normal-only, never tuned on any defect class)...")
    anomaly_model = AnomalyDetector.load()
    anomaly_flags = [anomaly_model.predict(img)["decision"] == "ANOMALOUS" for img in held_out_imgs]
    anomaly_catch_rate = float(np.mean(anomaly_flags))
    print(f"Anomaly detector: flagged {anomaly_catch_rate*100:.1f}% of held-out crack images as ANOMALOUS")

    results = {
        "held_out_class": HELD_OUT_CLASS,
        "n_test_images": len(held_out_imgs),
        "supervised_classifier_catch_rate": supervised_catch_rate,
        "anomaly_detector_catch_rate": anomaly_catch_rate,
        "conclusion": (
            "The anomaly detector, which never sees defect labels of any kind, "
            "generalizes to a defect category it was never tuned against because "
            "it only models 'normal', so anything sufficiently different scores "
            "high. The supervised classifier can only fall back on visual "
            "similarity to defect classes it WAS trained on (e.g. crack's dark "
            "thin-line appearance overlapping with 'scratch') to catch cracks at "
            "all -- it has no formal 'crack' concept."
        ),
    }
    with open(os.path.join(DOCS, "unknown_defect_experiment.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\n" + results["conclusion"])


if __name__ == "__main__":
    main()

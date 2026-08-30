"""
evaluation/evaluate_anomaly.py
Requirement 25/46: Anomaly Detection evaluation -- Precision, Recall, F1,
ROC-AUC on the test split (normal = negative class, any defect = positive).
"""
import os
import sys
import json
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.vision.anomaly import AnomalyDetector
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")


def main():
    model = AnomalyDetector.load()
    test_dir = os.path.join(DATA_ROOT, "test", "images")

    y_true, y_pred, scores = [], [], []
    per_class_detected = {}
    for cls in sorted(os.listdir(test_dir)):
        cls_dir = os.path.join(test_dir, cls)
        n_total, n_flagged = 0, 0
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            pred = model.predict(img)
            is_anomalous_true = 0 if cls == "normal" else 1
            is_anomalous_pred = 1 if pred["decision"] == "ANOMALOUS" else 0
            y_true.append(is_anomalous_true)
            y_pred.append(is_anomalous_pred)
            scores.append(pred["anomaly_score"])
            n_total += 1
            n_flagged += is_anomalous_pred
        per_class_detected[cls] = {"total": n_total, "flagged_anomalous": n_flagged, "rate": round(n_flagged / n_total, 3)}

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = roc_auc_score(y_true, scores)
    cm = confusion_matrix(y_true, y_pred).tolist()

    results = {
        "precision": p, "recall": r, "f1": f1, "roc_auc": auc,
        "confusion_matrix_normal_vs_anomalous": cm,
        "per_class_flag_rate": per_class_detected,
    }
    with open(os.path.join(DOCS, "anomaly_test_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("=== Anomaly detector evaluation on TEST set (normal vs any-defect) ===")
    print(f"Precision={p:.3f} Recall={r:.3f} F1={f1:.3f} ROC-AUC={auc:.3f}")
    print(f"Confusion matrix [normal, anomalous]:\n{np.array(cm)}")
    print("\nPer-class flag rate (fraction of each class flagged ANOMALOUS):")
    for cls, v in per_class_detected.items():
        print(f"  {cls:15s}: {v['flagged_anomalous']}/{v['total']} ({v['rate']*100:.1f}%)")


if __name__ == "__main__":
    main()

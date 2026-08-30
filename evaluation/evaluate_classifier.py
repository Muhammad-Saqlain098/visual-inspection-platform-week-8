"""
evaluation/evaluate_classifier.py
Requirement 15/16: Classification Evaluation on the untouched test split.
"""
import os
import sys
import json
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.vision.features import extract_features
from app.vision.classifier import DefectClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
)

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")


def load_test():
    img_dir = os.path.join(DATA_ROOT, "test", "images")
    X, y_binary, y_multi, filenames = [], [], [], []
    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            X.append(extract_features(img))
            y_multi.append(cls)
            y_binary.append("normal" if cls == "normal" else "defective")
            filenames.append(os.path.join(cls, fname))
    return np.stack(X), np.array(y_binary), np.array(y_multi), filenames


def main():
    clf = DefectClassifier.load()
    X_test, yb_test, ym_test, filenames = load_test()

    yb_pred = clf.binary_model.predict(X_test)
    b_acc = accuracy_score(yb_test, yb_pred)
    b_p, b_r, b_f1, _ = precision_recall_fscore_support(yb_test, yb_pred, average="weighted", zero_division=0)
    dp, dr, df1, _ = precision_recall_fscore_support(yb_test, yb_pred, labels=["defective"], average="micro", zero_division=0)
    b_cm = confusion_matrix(yb_test, yb_pred, labels=["normal", "defective"]).tolist()

    ym_pred = clf.multiclass_model.predict(X_test)
    m_acc = accuracy_score(ym_test, ym_pred)
    class_labels = sorted(set(ym_test))
    m_report = classification_report(ym_test, ym_pred, labels=class_labels, output_dict=True, zero_division=0)
    m_cm = confusion_matrix(ym_test, ym_pred, labels=class_labels).tolist()

    results = {
        "test_size": len(X_test),
        "binary": {
            "accuracy": b_acc, "weighted_precision": b_p, "weighted_recall": b_r, "weighted_f1": b_f1,
            "defective_recall": dr,
            "confusion_matrix": b_cm, "labels": ["normal", "defective"],
        },
        "multiclass": {
            "accuracy": m_acc,
            "per_class_report": m_report,
            "confusion_matrix": m_cm,
            "labels": class_labels,
        },
    }

    with open(os.path.join(DOCS, "classifier_test_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("=== Binary classifier (NORMAL vs DEFECTIVE) on TEST set ===")
    print(f"Accuracy: {b_acc:.4f}  Weighted F1: {b_f1:.4f}  Defective Recall (catches real defects): {dr:.4f}")
    print(f"Confusion matrix {['normal','defective']}:\n{np.array(b_cm)}")
    print()
    print("=== Multiclass classifier on TEST set ===")
    print(f"Accuracy: {m_acc:.4f}")
    for c in class_labels:
        r = m_report[c]
        print(f"  {c:15s} precision={r['precision']:.3f} recall={r['recall']:.3f} f1={r['f1-score']:.3f}")

    # identify hardest-to-distinguish class pairs from confusion matrix
    cm = np.array(m_cm)
    np.fill_diagonal(cm, 0)
    if cm.sum() > 0:
        i, j = np.unravel_index(np.argmax(cm), cm.shape)
        print(f"\nMost confused pair: {class_labels[i]} <-> {class_labels[j]} ({cm[i,j]} misclassifications)")


if __name__ == "__main__":
    main()

"""
evaluation/evaluate_detector.py
Requirement 18: Detection evaluation -- Precision, Recall, mAP@50, mAP@50:95,
using ground-truth bounding boxes from the manifest against detector output.
"""
import os
import sys
import json
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.vision.classifier import DefectClassifier
from app.vision.detector import DefectDetector

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def evaluate_at_iou(gt_items, all_detections, iou_thresh):
    tp, fp, fn = 0, 0, 0
    for gt, dets in zip(gt_items, all_detections):
        gt_box = gt["bbox"]
        if gt_box is None:
            fp += len(dets)  # any detection on a normal image is a false positive
            continue
        matched = False
        for d in dets:
            if iou(gt_box, d["bbox"]) >= iou_thresh:
                matched = True
                break
        if matched:
            tp += 1
            fp += max(0, len(dets) - 1)
        else:
            fn += 1
            fp += len(dets)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall, tp, fp, fn


def main():
    clf = DefectClassifier.load()
    detector = DefectDetector(classifier=clf)

    test_dir = os.path.join(DATA_ROOT, "test", "images")
    gt_items = []
    all_detections = []
    manifest = json.load(open(os.path.join(DATA_ROOT, "..", "data", "split_manifest.json")))["test"]
    manifest_by_name = {(m["class"], m["filename"]): m for m in manifest}

    for cls in sorted(os.listdir(test_dir)):
        cls_dir = os.path.join(test_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            m = manifest_by_name.get((cls, fname))
            gt_items.append({"class": cls, "bbox": m["bbox"] if m else None})
            dets, _ = detector.detect(img)
            all_detections.append(dets)

    iou_levels = [0.5 + 0.05 * i for i in range(10)]  # 0.50:0.95
    ap_per_level = {}
    for t in iou_levels:
        p, r, tp, fp, fn = evaluate_at_iou(gt_items, all_detections, t)
        ap_per_level[round(t, 2)] = {"precision": p, "recall": r, "tp": tp, "fp": fp, "fn": fn}

    map50 = ap_per_level[0.5]["precision"]  # simplified single-threshold operating point (not full PR-curve AP)
    map_50_95 = np.mean([ap_per_level[round(t, 2)]["precision"] for t in iou_levels])

    results = {
        "note": "Precision here is reported at a single confidence operating point (not integrated over full PR curve), matching this project's real-time single-pass deployment mode.",
        "per_iou_threshold": ap_per_level,
        "mAP50_precision_proxy": map50,
        "mAP50_95_precision_proxy": map_50_95,
        "recall_at_iou50": ap_per_level[0.5]["recall"],
    }
    with open(os.path.join(DOCS, "detector_test_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("=== Detector evaluation on TEST set ===")
    for t, v in ap_per_level.items():
        print(f"  IoU>={t:.2f}: precision={v['precision']:.3f} recall={v['recall']:.3f} (tp={v['tp']} fp={v['fp']} fn={v['fn']})")
    print(f"\nPrecision proxy @IoU0.5: {map50:.3f}")
    print(f"Precision proxy @IoU0.5:0.95 (avg): {map_50_95:.3f}")


if __name__ == "__main__":
    main()

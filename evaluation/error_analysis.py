"""
evaluation/error_analysis.py
Requirement 47/48: Error Analysis + Failure Taxonomy.

Selects incorrect predictions from the TEST split (binary + multiclass +
detector), tags each with a failure-taxonomy code, and writes a structured
report (docs/error_analysis.json) plus saves the offending images to
docs/error_examples/ for the report/demo video.
"""
import os
import sys
import json
import shutil
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.vision.features import extract_features
from app.vision.classifier import DefectClassifier
from app.vision.detector import DefectDetector
from app.preprocessing.quality import check_blur, check_brightness

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")
EXAMPLES_DIR = os.path.join(DOCS, "error_examples")

TAXONOMY = {
    "F01": "Poor Lighting", "F02": "Blur", "F03": "Small Defect", "F04": "Occlusion",
    "F05": "Annotation Error", "F06": "Class Confusion", "F07": "Background Confusion",
    "F08": "Localization Failure", "F09": "Threshold Error", "F10": "Unknown Defect",
    "F11": "Image Quality Failure", "F12": "Model Generalization Failure",
}


def guess_cause(true_cls, pred_cls, img):
    """Heuristic cause assignment for documentation purposes -- a human
    reviewer would confirm/override these in a real error-analysis pass."""
    ok_blur, _, blur_var = check_blur(img)
    ok_bright, _, brightness = check_brightness(img)
    if not ok_blur:
        return "F02", f"Laplacian variance {blur_var:.1f} is unusually low for this image"
    if not ok_bright:
        return "F01", f"Mean brightness {brightness:.1f} is unusually high/low for this image"
    if true_cls in ("pit",) and pred_cls in ("normal", "scratch"):
        return "F03", "Pit defects are small (a few pixels) and easily missed or confused with texture grain"
    if true_cls == "crack" and pred_cls in ("normal", "scratch"):
        return "F06", "Crack's thin dark line is visually similar to scratch, or subtle enough to read as normal grain"
    if true_cls == "normal" and pred_cls != "normal":
        return "F07", "Normal brushed-metal grain locally resembles a low-confidence defect pattern"
    return "F12", "Feature representation did not separate this sample from the wrong class"


def main():
    if os.path.exists(EXAMPLES_DIR):
        shutil.rmtree(EXAMPLES_DIR)
    os.makedirs(EXAMPLES_DIR, exist_ok=True)

    clf = DefectClassifier.load()
    detector = DefectDetector(classifier=clf)

    img_dir = os.path.join(DATA_ROOT, "test", "images")
    errors = []

    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            path = os.path.join(cls_dir, fname)
            img = cv2.imread(path)
            feat = extract_features(img).reshape(1, -1)

            m_pred = clf.multiclass_model.predict(feat)[0]
            m_conf = float(clf.multiclass_model.predict_proba(feat).max())
            b_classes = list(clf.binary_model.classes_)
            b_proba = clf.binary_model.predict_proba(feat)[0]
            b_pred = b_classes[int(np.argmax(b_proba))]
            b_true = "normal" if cls == "normal" else "defective"

            is_binary_error = b_pred != b_true
            is_multiclass_error = m_pred != cls

            if is_binary_error or is_multiclass_error:
                code, cause = guess_cause(cls, m_pred, img)
                error_id = f"ERR-{len(errors):03d}"
                out_path = os.path.join(EXAMPLES_DIR, f"{error_id}_{cls}_as_{m_pred}.jpg")
                cv2.imwrite(out_path, img)
                errors.append({
                    "error_id": error_id,
                    "image": os.path.join(cls, fname),
                    "true_class": cls,
                    "expected_binary": b_true,
                    "actual_binary": b_pred,
                    "expected_multiclass": cls,
                    "actual_multiclass": m_pred,
                    "multiclass_confidence": round(m_conf, 3),
                    "error_type": "false_accept" if (b_true == "defective" and b_pred == "normal") else (
                        "false_reject" if (b_true == "normal" and b_pred == "defective") else "class_confusion"
                    ),
                    "failure_code": code,
                    "failure_category": TAXONOMY[code],
                    "likely_cause": cause,
                    "proposed_improvement": _improvement_for(code),
                    "saved_image": out_path,
                })

    # also fold in detector localization failures (missed defects entirely)
    manifest = json.load(open(os.path.join(DATA_ROOT, "split_manifest.json")))["test"]
    manifest_by_name = {(m["class"], m["filename"]): m for m in manifest}
    for cls in sorted(os.listdir(img_dir)):
        if cls == "normal":
            continue
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            m = manifest_by_name.get((cls, fname))
            if not m or not m["bbox"]:
                continue
            img = cv2.imread(os.path.join(cls_dir, fname))
            dets, _ = detector.detect(img)
            if not dets:
                error_id = f"ERR-{len(errors):03d}"
                out_path = os.path.join(EXAMPLES_DIR, f"{error_id}_{cls}_missed_localization.jpg")
                cv2.imwrite(out_path, img)
                errors.append({
                    "error_id": error_id,
                    "image": os.path.join(cls, fname),
                    "true_class": cls,
                    "error_type": "poor_localization",
                    "failure_code": "F08",
                    "failure_category": TAXONOMY["F08"],
                    "likely_cause": "Candidate-region thresholding did not separate the defect from background at this contrast level",
                    "proposed_improvement": "Lower thresh_offset for low-contrast defect classes, or add a class-specific detection pass",
                    "saved_image": out_path,
                })
            if len(errors) >= 40:
                break
        if len(errors) >= 40:
            break

    selected = errors[:20] if len(errors) >= 20 else errors
    by_code = {}
    for e in selected:
        by_code[e["failure_code"]] = by_code.get(e["failure_code"], 0) + 1

    report = {
        "total_errors_found": len(errors),
        "errors_documented": len(selected),
        "failure_taxonomy": TAXONOMY,
        "failure_code_distribution": by_code,
        "errors": selected,
    }
    with open(os.path.join(DOCS, "error_analysis.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"Found {len(errors)} total errors, documented {len(selected)}.")
    print("Failure code distribution:", by_code)


def _improvement_for(code):
    return {
        "F01": "Add illumination normalization to the classifier's preprocessing (already done for the anomaly model)",
        "F02": "Reject on blur at intake instead of scoring (image-quality validation should already catch severe cases)",
        "F03": "Add a dedicated small-object multi-scale scan for pit-class candidates",
        "F06": "Add more crack/scratch contrastive training examples, or a class-specific shape descriptor (branching factor)",
        "F07": "Increase RandomForest training data or add a dedicated 'hard negative' mining pass on grain-heavy normals",
        "F08": "Lower the candidate-region threshold specifically for low-contrast defect types; consider a second detection pass at higher sensitivity for FAIL-adjacent cases",
        "F12": "Collect more real-world samples of this failure mode; classical features may be near their ceiling for this pattern",
    }.get(code, "Investigate further with additional labeled examples")


if __name__ == "__main__":
    main()

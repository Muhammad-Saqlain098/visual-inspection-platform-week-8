"""
training/populate_inspection_history.py
Runs the full InspectionPipeline over train+val+test images to populate a
realistic inspection history for the dashboard (History/Analytics pages),
and registers model versions in the model_versions table.
"""
import os
import sys
import json
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.pipeline import InspectionPipeline
from app.database.database import init_db
from app.database.repository import insert_inspection, register_model_version

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")


def main():
    conn = init_db()
    pipeline = InspectionPipeline()

    total = 0
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(DATA_ROOT, split, "images")
        for cls in sorted(os.listdir(img_dir)):
            cls_dir = os.path.join(img_dir, cls)
            for fname in sorted(os.listdir(cls_dir)):
                img = cv2.imread(os.path.join(cls_dir, fname))
                result, _heatmap = pipeline.run(img, save_evidence=True)
                insert_inspection(conn, result)
                total += 1

    def load_json(name):
        path = os.path.join(DOCS, name)
        return json.load(open(path)) if os.path.exists(path) else {}

    register_model_version(
        conn, "classifier_v1", "RandomForest (binary + multiclass)", "synthetic_metal_surface_v1",
        "2026-08-30", load_json("classifier_test_metrics.json"),
        "HOG+LBP+color features, 128px, no augmentation in production config (exp02 showed augmentation did not help this synthetic dataset).",
    )
    register_model_version(
        conn, "detector_v1", "Classical candidate-region + classifier scoring", "synthetic_metal_surface_v1",
        "2026-08-30", load_json("detector_test_metrics.json"),
        "Background-subtraction blob detector + multiclass classifier for box label/confidence.",
    )
    register_model_version(
        conn, "anomaly_v1", "PCA reconstruction error (linear autoencoder equivalent)", "synthetic_metal_surface_v1_normal_only",
        "2026-08-30", load_json("anomaly_test_metrics.json"),
        "Illumination-flattened 32x32 pixel vectors, 30 components, threshold calibrated on val set.",
    )

    print(f"Inserted {total} inspection records and registered 3 model versions.")


if __name__ == "__main__":
    main()

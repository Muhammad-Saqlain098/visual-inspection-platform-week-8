"""
evaluation/performance_analysis.py
Requirement 49/50: Performance Requirements + Throughput Analysis.
Runs the full InspectionPipeline over the test set, measuring per-stage
and total latency, then checks against the 60 products/minute (1 product/
second) production target.
"""
import os
import sys
import json
import time
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from app.pipeline import InspectionPipeline

DATA_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")


def main():
    pipeline = InspectionPipeline()
    img_dir = os.path.join(DATA_ROOT, "test", "images")

    all_timings = []
    stage_delta_records = []
    n = 0
    stage_order = ["quality_validation", "preprocessing", "detection", "anomaly_analysis", "decision", "evidence"]
    for cls in sorted(os.listdir(img_dir)):
        cls_dir = os.path.join(img_dir, cls)
        for fname in sorted(os.listdir(cls_dir)):
            img = cv2.imread(os.path.join(cls_dir, fname))
            result, _heatmap = pipeline.run(img, save_evidence=False)
            all_timings.append(result["processing_time_ms"])
            marks = result["stage_timings_ms"]
            deltas = {}
            prev = 0.0
            for s in stage_order:
                if s in marks:
                    deltas[s] = marks[s] - prev
                    prev = marks[s]
            stage_delta_records.append(deltas)
            n += 1

    all_timings = np.array(all_timings)
    avg_latency = float(all_timings.mean())
    p95_latency = float(np.percentile(all_timings, 95))
    max_latency = float(all_timings.max())
    throughput_ips = 1000.0 / avg_latency

    # average each stage's per-image delta only over images where that stage actually ran
    stage_deltas = {}
    for s in stage_order:
        vals = [d[s] for d in stage_delta_records if s in d]
        if vals:
            stage_deltas[s] = round(float(np.mean(vals)), 3)

    target_ms_per_product = 1000.0  # 60 products/min = 1/sec
    meets_target = avg_latency <= target_ms_per_product
    bottleneck = max(stage_deltas, key=stage_deltas.get) if stage_deltas else None

    results = {
        "n_images": n,
        "avg_latency_ms": round(avg_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "max_latency_ms": round(max_latency, 2),
        "throughput_images_per_second": round(throughput_ips, 2),
        "stage_breakdown_ms": stage_deltas,
        "stage_breakdown_note": "Each stage's ms figure is averaged only over the images that reached that stage (INVALID images skip detection/anomaly entirely, so they are excluded from those stage averages) -- this is why the stage sum exceeds avg_latency_ms, which is averaged over ALL images including fast INVALID ones.",
        "bottleneck_stage": bottleneck,
        "target_ms_per_product_at_60_per_min": target_ms_per_product,
        "meets_60_per_minute_target": meets_target,
    }

    with open(os.path.join(DOCS, "performance_analysis.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"Images processed: {n}")
    print(f"Avg latency: {avg_latency:.2f} ms   P95: {p95_latency:.2f} ms   Max: {max_latency:.2f} ms")
    print(f"Throughput: {throughput_ips:.1f} images/sec")
    print(f"Stage breakdown (ms): {stage_deltas}")
    print(f"Bottleneck stage: {bottleneck}")
    print(f"60 products/min (<=1000ms/product) target met: {meets_target}")


if __name__ == "__main__":
    main()

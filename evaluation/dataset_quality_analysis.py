"""
dataset_quality_analysis.py
Requirement 2: Dataset Quality Analysis.

Checks: corrupt images, exact duplicates (md5), near-duplicates (perceptual
hash / histogram correlation), class imbalance, resolution consistency,
missing masks for defect classes. Writes docs/dataset_quality_report.json
and prints a human-readable summary.
"""
import os
import json
import hashlib
import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
DOCS = os.path.join(os.path.dirname(__file__), "..", "docs")


def phash(img, hash_size=8):
    small = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    diff = gray[:, 1:] > gray[:, :-1]
    return diff.flatten()


def hamming(a, b):
    return int(np.count_nonzero(a != b))


def main():
    manifest = json.load(open(os.path.join(ROOT, "raw", "manifest.json")))
    report = {
        "total_images": len(manifest),
        "corrupt_images": [],
        "exact_duplicates": [],
        "near_duplicates": [],
        "class_distribution": {},
        "resolution_distribution": {},
        "missing_masks": [],
    }

    md5_map = {}
    hashes = []
    for m in manifest:
        path = os.path.join(ROOT, "raw", m["image_path"])
        img = cv2.imread(path)
        if img is None:
            report["corrupt_images"].append(m["filename"])
            continue
        h, w = img.shape[:2]
        report["resolution_distribution"][f"{w}x{h}"] = report["resolution_distribution"].get(f"{w}x{h}", 0) + 1
        report["class_distribution"][m["class"]] = report["class_distribution"].get(m["class"], 0) + 1

        with open(path, "rb") as fh:
            digest = hashlib.md5(fh.read()).hexdigest()
        if digest in md5_map:
            report["exact_duplicates"].append((m["filename"], md5_map[digest]))
        md5_map[digest] = m["filename"]

        hashes.append((m["filename"], phash(img)))

        if m["class"] != "normal" and not os.path.exists(os.path.join(ROOT, "raw", m["mask_path"])):
            report["missing_masks"].append(m["filename"])

    # near-duplicate scan (perceptual hash hamming distance <= 4 out of 64 bits)
    near_dupe_pairs = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            d = hamming(hashes[i][1], hashes[j][1])
            if d <= 4:
                near_dupe_pairs.append((hashes[i][0], hashes[j][0], d))
    report["near_duplicates"] = near_dupe_pairs

    counts = list(report["class_distribution"].values())
    report["class_imbalance_ratio"] = round(max(counts) / min(counts), 2) if counts else None

    os.makedirs(DOCS, exist_ok=True)
    with open(os.path.join(DOCS, "dataset_quality_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("=== Dataset Quality Report ===")
    print(f"Total images: {report['total_images']}")
    print(f"Corrupt images: {len(report['corrupt_images'])}")
    print(f"Exact duplicates: {len(report['exact_duplicates'])}")
    print(f"Near duplicates (phash<=4): {len(report['near_duplicates'])}")
    print(f"Missing masks: {len(report['missing_masks'])}")
    print(f"Resolution distribution: {report['resolution_distribution']}")
    print(f"Class distribution: {report['class_distribution']}")
    print(f"Class imbalance ratio (max/min): {report['class_imbalance_ratio']}")


if __name__ == "__main__":
    main()

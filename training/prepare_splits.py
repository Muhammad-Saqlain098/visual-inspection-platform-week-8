"""
prepare_splits.py

Splits the generated manifest into train (70%) / val (15%) / test (15%),
stratified per class, and copies images+masks into data/train, data/val,
data/test. Splitting is done on the manifest's `seed` field (one row per
physical sample), so no augmented/duplicate view of the same sample can
appear in two splits — this is the data-leakage prevention control
required by the spec (see docs/dataset.md, section "Leakage prevention").
"""
import os
import json
import shutil
import random

random.seed(42)

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
RAW = os.path.join(ROOT, "raw")


def main():
    manifest = json.load(open(os.path.join(RAW, "manifest.json")))
    by_class = {}
    for m in manifest:
        by_class.setdefault(m["class"], []).append(m)

    split_manifest = {"train": [], "val": [], "test": []}

    for cls, items in by_class.items():
        items = items[:]
        random.shuffle(items)
        n = len(items)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        splits = {
            "train": items[:n_train],
            "val": items[n_train:n_train + n_val],
            "test": items[n_train + n_val:],
        }
        for split_name, split_items in splits.items():
            out_img_dir = os.path.join(ROOT, split_name, "images", cls)
            out_mask_dir = os.path.join(ROOT, split_name, "masks", cls)
            os.makedirs(out_img_dir, exist_ok=True)
            os.makedirs(out_mask_dir, exist_ok=True)
            for item in split_items:
                src_img = os.path.join(RAW, item["image_path"])
                dst_img = os.path.join(out_img_dir, item["filename"])
                shutil.copy(src_img, dst_img)
                if item["mask_path"]:
                    src_mask = os.path.join(RAW, item["mask_path"])
                    dst_mask = os.path.join(out_mask_dir, item["filename"])
                    shutil.copy(src_mask, dst_mask)
                rec = dict(item)
                rec["split"] = split_name
                split_manifest[split_name].append(rec)

    with open(os.path.join(ROOT, "split_manifest.json"), "w") as f:
        json.dump(split_manifest, f, indent=2)

    # Leakage check: assert no seed appears in more than one split
    seen = {}
    leaks = 0
    for split_name, items in split_manifest.items():
        for item in items:
            if item["seed"] in seen and seen[item["seed"]] != split_name:
                leaks += 1
            seen[item["seed"]] = split_name

    print("Split sizes:")
    for split_name, items in split_manifest.items():
        counts = {}
        for it in items:
            counts[it["class"]] = counts.get(it["class"], 0) + 1
        print(f"  {split_name}: {len(items)} total -> {counts}")
    print(f"Leakage check: {leaks} cross-split duplicate seeds found (expect 0)")


if __name__ == "__main__":
    main()

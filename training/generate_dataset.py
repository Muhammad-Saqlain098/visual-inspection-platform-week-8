"""
generate_dataset.py

Synthetic Metal Surface Defect dataset generator.

WHY SYNTHETIC:
This fellowship sandbox has no GPU, a single CPU core, and no network access to
public dataset mirrors or pretrained-weight servers (see docs/dataset.md for the
full justification). Rather than skip the dataset-engineering requirements, this
script procedurally renders a metal-surface-inspection dataset with the same
structure a real factory dataset would have: a brushed/rolled metal background
texture per sample, five defect categories rendered with class-appropriate visual
rules, per-image bounding boxes + binary defect masks, and normal (defect-free)
samples. Every "physical sample" (base texture seed) is unique and is used in
exactly ONE split, which is what prevents data leakage across train/val/test.

Classes:
    0 normal
    1 scratch       - thin bright/dark elongated line
    2 crack         - jagged dark branching line
    3 dent          - dark radial-gradient blob (circular depression)
    4 pit            - small dark circular pockmarks (cluster)
    5 contamination - irregular blotchy stain patch
"""
import os
import json
import random
import hashlib
import numpy as np
import cv2

random.seed(42)
np.random.seed(42)

CLASSES = ["normal", "scratch", "crack", "dent", "pit", "contamination"]
IMG_SIZE = 256
OUT_ROOT = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_DIR = os.path.join(OUT_ROOT, "raw")

# per-class sample counts -> total ~700 images (exceeds the 500 minimum, near the 1000 preferred)
COUNTS = {
    "normal": 260,
    "scratch": 100,
    "crack": 90,
    "dent": 90,
    "pit": 90,
    "contamination": 90,
}


def metal_texture(seed):
    """Base brushed-metal background, unique per physical-sample seed."""
    rng = np.random.RandomState(seed)
    base = rng.normal(loc=150, scale=10, size=(IMG_SIZE, IMG_SIZE)).astype(np.float32)
    # brushed directional grain
    kernel = np.ones((1, 25), np.float32) / 25
    grain = cv2.filter2D(base, -1, kernel)
    # low-frequency lighting gradient (simulates uneven factory lighting)
    gy, gx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    angle = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(angle) * gx + np.sin(angle) * gy) / IMG_SIZE
    lighting = grad * rng.uniform(5, 20)
    img = grain + lighting
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    # slight blue-grey metal tint
    img[:, :, 0] = np.clip(img[:, :, 0].astype(int) + 8, 0, 255)
    return img


def add_scratch(img, rng):
    x1, y1 = rng.randint(20, IMG_SIZE - 20, size=2)
    length = rng.randint(60, 160)
    angle = rng.uniform(0, np.pi)
    x2 = int(np.clip(x1 + length * np.cos(angle), 0, IMG_SIZE - 1))
    y2 = int(np.clip(y1 + length * np.sin(angle), 0, IMG_SIZE - 1))
    thickness = rng.randint(1, 3)
    color = (60, 60, 60) if rng.rand() > 0.3 else (220, 220, 220)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    cv2.line(mask, (x1, y1), (x2, y2), 255, thickness)
    mask = cv2.GaussianBlur(mask, (3, 3), 0)
    img[mask > 30] = color
    return mask, (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))


def add_crack(img, rng):
    x, y = rng.randint(40, IMG_SIZE - 40, size=2)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    pts = [(x, y)]
    cx, cy = x, y
    n_segments = rng.randint(4, 8)
    for _ in range(n_segments):
        cx = int(np.clip(cx + rng.randint(-25, 25), 0, IMG_SIZE - 1))
        cy = int(np.clip(cy + rng.randint(-25, 25), 0, IMG_SIZE - 1))
        pts.append((cx, cy))
    for i in range(len(pts) - 1):
        cv2.line(mask, pts[i], pts[i + 1], 255, rng.randint(1, 2))
        if rng.rand() > 0.5:  # branch
            bx = int(np.clip(pts[i][0] + rng.randint(-15, 15), 0, IMG_SIZE - 1))
            by = int(np.clip(pts[i][1] + rng.randint(-15, 15), 0, IMG_SIZE - 1))
            cv2.line(mask, pts[i], (bx, by), 255, 1)
    img[mask > 30] = (25, 25, 25)
    ys, xs = np.where(mask > 0)
    return mask, (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def add_dent(img, rng):
    cx, cy = rng.randint(40, IMG_SIZE - 40, size=2)
    r = rng.randint(15, 35)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    cv2.circle(mask, (cx, cy), r, 255, -1)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)
    darken = (mask.astype(np.float32) / 255.0) * 60
    for c in range(3):
        img[:, :, c] = np.clip(img[:, :, c].astype(np.float32) - darken, 0, 255).astype(np.uint8)
    return mask, (cx - r, cy - r, cx + r, cy + r)


def add_pit(img, rng):
    cx, cy = rng.randint(40, IMG_SIZE - 40, size=2)
    n_pits = rng.randint(3, 7)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    xs, ys = [], []
    for _ in range(n_pits):
        px = int(np.clip(cx + rng.randint(-20, 20), 0, IMG_SIZE - 1))
        py = int(np.clip(cy + rng.randint(-20, 20), 0, IMG_SIZE - 1))
        r = rng.randint(2, 5)
        cv2.circle(mask, (px, py), r, 255, -1)
        cv2.circle(img, (px, py), r, (40, 40, 40), -1)
        xs += [px - r, px + r]
        ys += [py - r, py + r]
    return mask, (min(xs), min(ys), max(xs), max(ys))


def add_contamination(img, rng):
    cx, cy = rng.randint(40, IMG_SIZE - 40, size=2)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    n_blobs = rng.randint(3, 6)
    xs, ys = [], []
    for _ in range(n_blobs):
        bx = int(np.clip(cx + rng.randint(-25, 25), 0, IMG_SIZE - 1))
        by = int(np.clip(cy + rng.randint(-25, 25), 0, IMG_SIZE - 1))
        r = rng.randint(8, 20)
        cv2.circle(mask, (bx, by), r, 255, -1)
        xs += [bx - r, bx + r]
        ys += [by - r, by + r]
    mask = cv2.GaussianBlur(mask, (9, 9), 0)
    stain_color = np.array([30, 90, 110], dtype=np.float32)  # rust/oil-like stain
    alpha = (mask.astype(np.float32) / 255.0)[..., None] * 0.55
    img[:] = (img.astype(np.float32) * (1 - alpha) + stain_color * alpha).astype(np.uint8)
    return mask, (min(xs), min(ys), max(xs), max(ys))


DEFECT_FN = {
    "scratch": add_scratch,
    "crack": add_crack,
    "dent": add_dent,
    "pit": add_pit,
    "contamination": add_contamination,
}


def gen_sample(cls, seed):
    rng = np.random.RandomState(seed)
    img = metal_texture(seed)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), np.uint8)
    bbox = None
    if cls != "normal":
        mask, bbox = DEFECT_FN[cls](img, rng)
    # sensor noise (always present, mild)
    noise = rng.normal(0, 4, img.shape).astype(np.float32)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return img, mask, bbox


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    manifest = []
    seed_counter = 0
    for cls, count in COUNTS.items():
        cls_img_dir = os.path.join(RAW_DIR, "images", cls)
        cls_mask_dir = os.path.join(RAW_DIR, "masks", cls)
        os.makedirs(cls_img_dir, exist_ok=True)
        os.makedirs(cls_mask_dir, exist_ok=True)
        for i in range(count):
            seed = 10000 * (CLASSES.index(cls) + 1) + i  # unique seed -> unique "physical sample"
            img, mask, bbox = gen_sample(cls, seed)
            fname = f"{cls}_{i:04d}.png"
            cv2.imwrite(os.path.join(cls_img_dir, fname), img)
            if cls != "normal":
                cv2.imwrite(os.path.join(cls_mask_dir, fname), mask)
            area_ratio = float((mask > 0).sum()) / (IMG_SIZE * IMG_SIZE) if bbox else 0.0
            manifest.append({
                "filename": fname,
                "class": cls,
                "seed": seed,
                "image_path": os.path.join("images", cls, fname),
                "mask_path": os.path.join("masks", cls, fname) if cls != "normal" else None,
                "bbox": [int(v) for v in bbox] if bbox else None,
                "area_ratio": round(area_ratio, 5),
                "sample_hash": hashlib.md5(str(seed).encode()).hexdigest()[:10],
            })
            seed_counter += 1

    with open(os.path.join(RAW_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Generated {len(manifest)} images across {len(COUNTS)} classes.")
    for cls, count in COUNTS.items():
        print(f"  {cls:15s}: {count}")


if __name__ == "__main__":
    main()

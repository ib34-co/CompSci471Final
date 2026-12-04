"""
evaluate_real.py
----------------
EXTERNAL TEST: does a CNN trained only on cartoon images work on real photos?

The model is trained exactly as before (tank_cnn.py on the cartoon data/ folder).
This script then tests it, without any more training, on the real photographs
listed in manifest.csv (downloaded with download_images.py into images/).

    tank          -> should be TANK
    apc, ifv      -> should be NOT TANK   (tracked, armored "hard negatives")

Each photo is center-cropped to a square and resized to the size the model was
trained at (64 x 64), exactly like the cartoon images.

Prints: every prediction, a confusion matrix, accuracy, and accuracy broken down
by vehicle type and camera view. Saves heatmaps to visuals/real_photos/.

Usage:
    python download_images.py      # once
    python tank_cnn.py             # trains on cartoons, then runs this automatically
    python evaluate_real.py        # or run it on its own with the saved model
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch
from PIL import Image

import tank_cnn

TANK_CLASSES = {"tank"}
NOT_TANK_CLASSES = {"apc", "ifv"}
OUT_DIR = os.path.join("visuals", "real_photos")


def load_photo(path, size=None):
    """Center square crop -> resize to the model's image size -> tensor (3, H, W)."""
    size = size or tank_cnn.IMG_SIZE
    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w - side) // 2 + side, (h - side) // 2 + side))
    img = img.resize((size, size), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def load_real_photos(manifest="manifest.csv", images="images", size=None):
    """Returns (samples, info): samples = [(tensor, label, name)], info = per-photo details."""
    if not os.path.isfile(manifest):
        return [], []
    samples, info = [], []
    with open(manifest, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cls = row["class"].strip().lower()
            if cls not in TANK_CLASSES | NOT_TANK_CLASSES:
                continue
            path = os.path.join(images, row["class"], row["view"], row["filename"])
            if not os.path.isfile(path):
                continue
            label = 1 if cls in TANK_CLASSES else 0
            name = f"{row['id']}_{row['vehicle_or_scene'].replace(' ', '_')}"
            samples.append((load_photo(path, size), label, name))
            info.append({"id": row["id"], "class": cls, "view": row["view"], "path": path})
    return samples, info


def evaluate_real(model, manifest="manifest.csv", images="images", visuals=True, size=None):
    size = size or tank_cnn.IMG_SIZE
    samples, info = load_real_photos(manifest, images, size)
    print("\n" + "=" * 60)
    print("  EXTERNAL TEST: cartoon-trained model on REAL photos")
    print("=" * 60)
    if not samples:
        print(f"No real photos found in '{images}/'. Run  python download_images.py  first.")
        return None
    n_tank = sum(s[1] for s in samples)
    print(f"{len(samples)} real photos ({n_tank} tank, {len(samples) - n_tank} not tank: "
          f"APCs/IFVs), resized to {size}x{size}. "
          "None were used for training.")

    acc = tank_cnn.evaluate(model, samples)       # predictions + confusion matrix + accuracy

    # breakdowns: which kinds of vehicles / camera views does it get right?
    model.eval()
    with torch.no_grad():
        preds = (model(torch.stack([s[0] for s in samples])) > 0).long().tolist()
    for key, title in (("class", "vehicle type"), ("view", "camera view")):
        print(f"\nAccuracy by {title}:")
        groups = {}
        for d, s, p in zip(info, samples, preds):
            groups.setdefault(d[key], []).append(p == s[1])
        for g, ok in sorted(groups.items()):
            print(f"  {g:<15} {sum(ok)}/{len(ok)} correct")

    with open(manifest, newline="", encoding="utf-8") as f:
        missing = sum(1 for _ in csv.DictReader(f)) - len(samples)
    if missing > 0:
        print(f"\n({missing} photos in manifest.csv are not downloaded yet; "
              "run  python download_images.py  again to get them.)")

    if visuals:
        import visualize
        saved = [visualize.test_grid(model, samples, out_dir=OUT_DIR)]
        for img, label, name in samples:
            saved.append(visualize.explain_image(model, img, name, true_label=label,
                                                 out_dir=OUT_DIR, verbose=False))
        if all(saved):
            print(f"Heatmaps saved to {OUT_DIR}/ (test_heatmaps.png + explain_<photo>.png)")
    return acc


def main():
    ap = argparse.ArgumentParser(description="Test the cartoon-trained CNN on real photos")
    ap.add_argument("--model", default=tank_cnn.MODEL_PATH)
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--images", default="images")
    ap.add_argument("--no-visuals", action="store_true")
    args = ap.parse_args()
    model = tank_cnn.load_model(args.model)        # restores the training image size
    if evaluate_real(model, args.manifest, args.images, visuals=not args.no_visuals) is None:
        sys.exit(1)


if __name__ == "__main__":
    main()

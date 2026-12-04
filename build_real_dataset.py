"""
build_real_dataset.py
---------------------
Turns the real-world photos listed in manifest.csv (downloaded with
download_images.py into images/<class>/<view>/) into a TANK vs NOT TANK
dataset that tank_cnn.py can train on.

Labels
    tank          -> data_real/tank/      (label 1)
    apc, ifv      -> data_real/not_tank/  (label 0)  "hard negatives": tracked,
                                                      armored, look a lot like tanks

Why augmentation?
    There are only 14 source photos. Each photo is turned into several
    slightly different copies (random crop/zoom, mirror, brightness, contrast,
    color, small rotation). Copy 00 is always the clean, un-augmented photo.

Why the "__" in file names?
    Files are named <photo id>__<copy #>.png (e.g. T001__03.png). tank_cnn.py
    reads the part before "__" and keeps ALL copies of one photo in the SAME
    split, so the test set is always made of photos the model has never seen
    (otherwise it could "cheat" by recognizing a flipped copy of a training photo).

Usage
    python download_images.py                       # 1. get the photos
    python build_real_dataset.py                    # 2. data_real/ (10 copies per photo)
    python tank_cnn.py --data data_real --img-size 128   # 3. train + test

    python build_real_dataset.py --copies 20
    python build_real_dataset.py --include-cartoon data --out data_mixed   # real + cartoon
"""

import argparse
import csv
import os
import random
import shutil
import sys

from PIL import Image, ImageEnhance, ImageOps

TANK_CLASSES = {"tank"}
NOT_TANK_CLASSES = {"apc", "ifv"}
SAVE_SIZE = 160  # saved size; tank_cnn.py resizes again with --img-size


def square_crop(img, scale=1.0, cx=0.5, cy=0.5):
    """Crop a square covering `scale` of the shorter side, centered at (cx, cy)."""
    w, h = img.size
    side = int(min(w, h) * scale)
    left = int(min(max(cx * w - side / 2, 0), w - side))
    top = int(min(max(cy * h - side / 2, 0), h - side))
    return img.crop((left, top, left + side, top + side))


def augment(img, rng):
    """One random, label-preserving variation of a photo."""
    img = square_crop(img, scale=rng.uniform(0.75, 1.0),
                      cx=rng.uniform(0.4, 0.6), cy=rng.uniform(0.4, 0.6))
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    img = img.rotate(rng.uniform(-8, 8), resample=Image.BILINEAR, expand=False,
                     fillcolor=tuple(int(c) for c in img.resize((1, 1)).getpixel((0, 0))))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.25))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.25))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.6, 1.3))
    # grayscale sometimes, for BOTH classes, so "gray photo" can't become a class cue
    # (one tank photo in the manifest is black-and-white)
    if rng.random() < 0.2:
        img = ImageOps.grayscale(img).convert("RGB")
    return img


def main():
    ap = argparse.ArgumentParser(description="Build TANK / NOT TANK dataset from real photos")
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--images", default="images", help="folder made by download_images.py")
    ap.add_argument("--out", default="data_real")
    ap.add_argument("--copies", type=int, default=10, help="images per source photo (copy 00 = clean)")
    ap.add_argument("--include-cartoon", metavar="DIR",
                    help="also copy the cartoon dataset (e.g. data) into the output")
    ap.add_argument("--seed", type=int, default=471)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    for sub in ("tank", "not_tank"):
        folder = os.path.join(args.out, sub)
        if os.path.isdir(folder):
            shutil.rmtree(folder)       # rebuild from scratch each time
        os.makedirs(folder)

    used, missing, counts = [], [], {}
    for row in rows:
        cls = row["class"].strip().lower()
        if cls in TANK_CLASSES:
            sub = "tank"
        elif cls in NOT_TANK_CLASSES:
            sub = "not_tank"
        else:
            print(f"  skipping {row['id']}: unknown class '{cls}'")
            continue
        path = os.path.join(args.images, row["class"], row["view"], row["filename"])
        if not os.path.isfile(path):
            missing.append(row["id"])
            continue
        photo = Image.open(path).convert("RGB")
        for i in range(args.copies):
            img = square_crop(photo) if i == 0 else augment(photo, rng)
            img = img.resize((SAVE_SIZE, SAVE_SIZE), Image.LANCZOS)
            img.save(os.path.join(args.out, sub, f"{row['id']}__{i:02d}.png"))
        used.append(row)
        key = (sub, cls, row["view"])
        counts[key] = counts.get(key, 0) + 1

    if not used:
        sys.exit(f"No photos found in '{args.images}/'. Run  python download_images.py  first.")

    if args.include_cartoon:
        for sub in ("tank", "not_tank"):
            src = os.path.join(args.include_cartoon, sub)
            for name in sorted(os.listdir(src)):
                shutil.copy(os.path.join(src, name), os.path.join(args.out, sub, "cartoon_" + name))

    print(f"Built '{args.out}/' from {len(used)} source photos x {args.copies} copies")
    print(f"  {'label':<9} {'class':<6} {'view':<15} photos")
    for (sub, cls, view), n in sorted(counts.items()):
        print(f"  {sub:<9} {cls:<6} {view:<15} {n}")
    for sub in ("tank", "not_tank"):
        n = len(os.listdir(os.path.join(args.out, sub)))
        print(f"  -> {args.out}/{sub}: {n} images")
    if missing:
        print(f"  Missing (not downloaded): {', '.join(missing)}")
    if args.include_cartoon:
        print(f"  (includes cartoon images from '{args.include_cartoon}/')")


if __name__ == "__main__":
    main()

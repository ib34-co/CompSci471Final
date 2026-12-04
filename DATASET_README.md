# Real-world Tank / Tracked APC / IFV Starter Dataset

This is a **curated starter dataset builder**, not a completed large-scale training corpus. It contains 14 verified image records, source-page links, creator/photographer attribution, license information, viewpoint tags, a downloader, and an annotation template. Image binaries are intentionally not embedded in this package; run the downloader on a machine with internet access to fetch them from their original hosts.

## Contents

- `manifest.csv` — one row per source image with class, viewpoint, URL, provenance, and license.
- `download_images.py` — downloads the manifest into `images/<class>/<view>/`.
- `annotations/annotation_template.csv` — blank normalized bounding-box fields for YOLO-style annotation.
- `data.yaml.template` — example three-class YOLO configuration after you create train/val/test folders.
- `requirements.txt` — downloader dependency.

## Class design

Use three distinct classes:

- `tank`: main battle tanks and light tanks.
- `apc`: tracked armored personnel carriers such as M113 and Type 63 APC.
- `ifv`: infantry fighting vehicles such as Bradley. Keep this as its own class because your instructor specifically called out IFVs as visually similar hard negatives; don't silently relabel IFVs as APCs.

If the final model is only meant to detect tanks, you can instead train a single `tank` class and use APC/IFV photographs as negative images with empty label files. For a three-way vehicle identifier, annotate every vehicle as one of the three classes.

## Viewpoint tags

- `side`: approximately lateral view.
- `side_oblique` / `front_oblique`: three-quarter view; not a pure side view.
- `top`: a view substantially from above.
- `top_oblique` / `aerial_oblique`: elevated aerial view, but not necessarily directly overhead.

The current top/overhead group is intentionally smaller than the side group. Expand it before making claims about reliable top-down generalization.

## Download

From this directory:

```bash
python -m pip install -r requirements.txt
python download_images.py
```

The script keeps going if one host fails and writes `download_report.csv`. Review downloaded files before training; URLs or website availability can change.

## Annotation and splits

1. Inspect each downloaded image and draw one bounding box per visible tank/APC/IFV instance using CVAT, LabelImg, or Roboflow Annotate.
2. Use YOLO format: `class_id x_center y_center width height`, with all coordinates normalized to 0–1. Class IDs in `data.yaml.template`: tank=0, apc=1, ifv=2.
3. Split by **source photograph / sequence / vehicle scene**, not by augmented copies. Never put a crop or transformed copy of a photo in both train and test.
4. Keep a final external test set from a source not used during training. Include different vehicles, backgrounds, locations, camera angles, and image styles.
5. Ensure each split includes both side and overhead/elevated views; do not let viewpoint correlate perfectly with class.

The supplied `annotation_template.csv` is a worksheet, not completed ground-truth annotation. Several images contain more than one visible vehicle; annotate every target instance if using object detection.

## Licensing and attribution

Each record identifies its source page, creator/photographer, and the license shown on that page when curated. Keep `manifest.csv` with the dataset. Wikimedia CC BY / CC BY-SA images require attribution; CC BY-SA also has share-alike obligations for adaptations. DVIDS records marked Public Domain should still be attributed and used consistently with DVIDS/DoD copyright and non-endorsement notices. Re-check the individual source page before redistribution or publication, because the source page's license terms govern.

## Important limitation

This is a small seed collection for setting up your experiment, not enough by itself to support a strong final model. Add many more independently sourced photographs per class and view, especially more tracked APC top-down images. Your report should describe this as a curated seed set until the expanded dataset is collected and split.

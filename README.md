# CompSci471Final
# Ilan Brejt, Grant Stec

## Basic CNN: Tank vs. Not-Tank Image Classification

A terminal-based Python project that trains a small Convolutional Neural Network (PyTorch) to classify
cartoon-style military vehicle images as **TANK** (label 1) or **NOT TANK** (label 0).
All imagery is self-generated and synthetic (non-operational).

### Files

| File | Purpose |
|---|---|
| `generate_dataset.py` | Draws the 40-image synthetic dataset (20 tanks, 20 trucks / wheeled APCs / jeeps) |
| `data/tank/`, `data/not_tank/` | The labeled dataset (folder name = label) |
| `tank_cnn.py` | Loads data, splits 70/15/15, builds + trains the CNN, evaluates, and predicts new images |
| `visualize.py` | Draws what the CNN is looking at: heatmaps, filter votes, learned filters, feature maps |
| `visuals/` | Pictures made by `visualize.py` (created when you run the program) |
| `manifest.csv`, `ATTRIBUTION.md` | 14 real photos (6 tanks, 6 tracked APCs, 2 Bradley IFVs) with sources and licenses |
| `download_images.py` | Downloads those photos into `images/<class>/<view>/` (see `DATASET_README.md`) |
| `evaluate_real.py` | Tests the cartoon-trained model on the real photos (runs automatically from `tank_cnn.py`) |
| `build_real_dataset.py` | Optional: turns the photos into a training dataset in `data_real/` |
| `tank_cnn.pt` | Saved trained weights (created when you run `tank_cnn.py`) |
| `loss_curve.png` | Training vs. validation loss graph (created if matplotlib is installed) |

### Setup

```bash
pip install -r requirements.txt
```

### Run

```bash
python generate_dataset.py     # only needed if data/ is missing (images are already in the repo)
python tank_cnn.py             # full demo: load -> split -> train -> test -> try your own image
```

Other options:

```bash
python tank_cnn.py --predict data/tank/tank_05.png   # classify one image with the saved model
python tank_cnn.py --epochs 100 --lr 0.001           # change hyperparameters
python tank_cnn.py --no-interactive                  # skip the "enter an image path" prompt
python visualize.py data/tank/tank_05.png --filters  # heatmap + layer pictures for one image
python generate_dataset.py --out new_images --seed 5 # make brand-new unseen images to test on
```

### External test on real photos (cartoon-trained model)

The model is **trained only on the cartoon images** (unchanged), then tested, with no extra training,
on 14 real photographs: 6 tanks plus 8 **hard negatives**, tracked APCs (M113, Type 63) and Bradley IFVs.
These look much more like tanks than the cartoon trucks and jeeps do, and they include side, oblique
and top-down views. This measures whether what the CNN learned from cartoons carries over to real vehicles.

```bash
pip install -r requirements.txt
python download_images.py      # downloads the photos into images/ (re-run to fetch any that failed)
python tank_cnn.py             # trains on cartoons, tests on cartoons, THEN tests on the real photos
python evaluate_real.py        # (optional) re-run only the real-photo test with the saved model
```

- Photo labels: `tank` -> TANK; `apc`, `ifv` -> NOT TANK. Each photo is center-cropped to a square and
  resized to 64x64, like the cartoon images.
- Output: each prediction, a confusion matrix, accuracy, and accuracy by vehicle type and by camera view.
- Heatmaps for every photo are saved to `visuals/real_photos/`. Use them to see whether the model looks
  at the vehicle (tracks, turret, gun) or at the background.
- Wikimedia may answer "429 Too Many Requests". The downloader now waits and retries, and skips photos
  it already has, so simply run it again if some still fail.
- The photos are not stored in git (license attribution in `ATTRIBUTION.md`, details in `DATASET_README.md`).

Optional experiment, training on the photos instead: `python build_real_dataset.py` makes `data_real/`
(10 augmented copies per photo, kept together in one split), then
`python tank_cnn.py --data data_real --img-size 128 --model tank_cnn_real.pt`.
With so few photos this is unreliable; the main project uses the photos only for evaluation.

### Testing and reproducibility

```bash
python -m unittest -v test_tank_cnn     # 12 correctness tests (layer sizes, vote math, split leakage, ROC/PR math, training)
python make_report_figures.py           # re-runs every experiment in the final presentation
```

`make_report_figures.py` trains the final model (seed 471), the first (overfitting) version, a **baseline**
(logistic regression on raw pixels, no convolution, same 28 training images), a 10-seed sweep, and evaluates on
the 6-image test set, 200 newly generated cartoon images, and the real photos. It saves charts and
`results.json` to `report_figures/`.

| Model | 200 new cartoons | Avg. over 10 seeds | ROC AUC | Real photos (AUC) |
|---|---|---|---|---|
| Chance | 50% | 50% | 0.50 | 0.50 |
| Pixel logistic regression (12,289 weights) | 54% | 57% | 0.58 | 0.00 |
| **CNN (1,793 weights)** | **94%** | **78%** | **0.99** | **0.00** |

Threshold trade-off on the 200 new cartoons: 0.50 -> 6 false alarms / 6 missed tanks; 0.80 -> 1 / 17; 0.95 -> 0 / 43.

### What the program does

1. **Loads** every image in `data/tank` (label 1) and `data/not_tank` (label 0), resized to 64x64 RGB.
2. **Displays** the number of images in each category (20 / 20).
3. **Splits** 70 / 15 / 15, balanced by class: 28 training, 6 validation, 6 testing.
   Test images are never used for training or for choosing the model.
4. **Builds** the CNN:

   ```
   Input 3x64x64
   Conv2D 3->8,  5x5, stride 2, padding 2 -> ReLU -> MaxPool 2x2   => 8 x 16 x 16
   Conv2D 8->16, 3x3, stride 1, padding 1 -> ReLU -> MaxPool 2x2   => 16 x 8 x 8
   Global MaxPool (8x8 -> 1x1)                                     => 16 values
   Linear 16 -> 1  (classification output; > 0.5 probability = TANK)
   ```
   Output size per conv layer = `(W - K + 2P) / S + 1`. ~1,800 trainable parameters in total.
5. **Trains** with binary cross-entropy loss, backpropagation, and the Adam optimizer, printing
   training loss, validation loss, and validation accuracy every epoch. Images are randomly mirrored
   left/right during training so direction doesn't matter. The weights from the epoch with the lowest
   **validation** loss are kept.
6. **Tests** on the 6 held-out images and prints each prediction, the confusion matrix
   (TP / TN / FP / FN), and test accuracy.
7. **Explains** its decisions with pictures saved to `visuals/` (see below).
8. **Prompts** for a path to any new image and prints TANK / NOT TANK with a confidence,
   plus a heatmap of what it looked at.

### Seeing what the CNN looks at (`visualize.py`)

Because the model ends in global max pooling and one output layer, its decision splits exactly into
per-filter votes:

```
score = w1*max(map1) + w2*max(map2) + ... + w16*max(map16) + bias      (score > 0 -> TANK)
```

Each of the 16 layer-2 filters fires at the one spot where its pattern is strongest, and casts a vote
(weight x strength). Positive weight = evidence for TANK, negative = evidence for NOT TANK.
The terminal prints the totals, e.g. `TANK filters +14.46 | NOT-TANK filters -9.72 | bias +0.18 => score +4.92`.

| Picture | What it shows |
|---|---|
| `visuals/test_heatmaps.png` | Every test image with a heatmap: **red** = evidence for TANK, **blue** = evidence for NOT TANK |
| `visuals/explain_<image>.png` | One image: TANK evidence, NOT-TANK evidence, the spot where each filter fired (circle size = vote strength), and a bar chart of all 16 votes |
| `visuals/filters.png` | The 8 learned 5x5 first-layer filters, what layer 1 outputs (edges/colors), and what each layer-2 filter responds to |

The heatmap is a class activation map (CAM): every layer-2 feature map multiplied by its output
weight and added up, then enlarged back to 64x64.

**What it shows (default run):**
- **Tanks are recognized by their tracks.** The long band of small road wheels lights up red, and one
  layer-2 filter (#14) acts as a "track detector", firing only on that band. The gun barrel gets very
  little credit.
- **Non-tanks are recognized by big, separate wheels**, which light up blue.
- **Mistake-prone cue:** a truck's long dark chassis bar gets a little TANK credit because it looks
  like a track, a good example of a CNN using a shortcut feature instead of the "whole tank".
- **Dead filters:** about half of the first-layer filters output all zeros (ReLU zeroes every value),
  so the model uses only part of its capacity, which likely explains the seeds that get stuck near 50%.
- **Padding artifacts:** some filters fire along the image border, where zero padding creates an
  artificial edge.

### Results (default seed 471, 60 epochs)

- Test accuracy: **100% (6/6)**. TP = 3, TN = 3, FP = 0, FN = 0
- On 50 brand-new images made with a different generator seed: **47/50 (94%)**

### Notes for discussion

- **Overfitting:** the first version flattened the 16x8x8 feature map into a 1,024-input layer.
  It memorized the 28 training images (training loss fell, validation loss rose) and scored 50% on test.
  Replacing that with global max pooling (16 inputs) fixed it. The loss graph shows this effect early on:
  validation loss rises for about 20 epochs before the convolution filters learn general features.
- **Small-data variance:** with only 6 test images, each one is worth 16.7%. Different `--seed` values
  (which change the split and starting weights) gave between 50% and 100% test accuracy, and a few
  seeds get stuck near 50%. More images would make the results more stable.
- **Using your own images:** drop `.png`/`.jpg` files into `data/tank` and `data/not_tank`
  (cartoon / video-game / synthetic only). Any size works; they are resized automatically.

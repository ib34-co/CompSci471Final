"""
visualize.py
------------
Shows WHAT the Tank CNN is looking at when it makes a decision.

Why this works exactly for our model
------------------------------------
After the last ReLU the CNN has 16 feature maps (16 x 16 each). Global max pooling
keeps only the single strongest value of each map, and the output layer is

    score = w1*max(map1) + w2*max(map2) + ... + w16*max(map16) + bias
    score > 0  -> TANK      score < 0 -> NOT TANK

So every filter casts a "vote" = weight x strongest response, at one pixel location.
  * positive weight  -> that filter's pattern is evidence FOR tank
  * negative weight  -> that filter's pattern is evidence AGAINST tank (NOT TANK)

Pictures this file makes (saved to the visuals/ folder):
  1. explain_<image>.png  - original | TANK-evidence heatmap | NOT-TANK-evidence heatmap
                            | where each filter "fired" + bar chart of every filter's vote
  2. test_heatmaps.png    - heatmap for every test image with prediction (right/wrong)
  3. filters.png          - the 8 learned first-layer 5x5 filters + what each layer "sees"

Heatmap = class activation map (CAM): sum over filters of (weight x feature map),
stretched back up to the image size. Red = pushes toward TANK, blue = toward NOT TANK.

Usage:
    python visualize.py path/to/image.png      # explain one image with the saved model
    python visualize.py --filters data/tank/tank_01.png
(tank_cnn.py also calls these automatically after training.)
"""

import os

import numpy as np
import torch
import torch.nn.functional as F

OUT_DIR = "visuals"


def _plt():
    """Import matplotlib only when needed (so training still runs without it)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("  (install matplotlib to get the visual explanations:  pip install matplotlib)")
        return None


# ---------------------------------------------------------------- core math
def analyze(model, img):
    """
    img: tensor (3, H, W). Returns a dict with everything the pictures need.
    """
    model.eval()
    with torch.no_grad():
        x = img.unsqueeze(0)
        conv1 = model.features[1](model.features[0](x))      # after conv1 + ReLU  (8 x 32 x 32)
        pool1 = model.features[2](conv1)                      # (8 x 16 x 16)
        maps = model.features[4](model.features[3](pool1))[0]  # after conv2 + ReLU (16 x 16 x 16)

        w = model.classifier.weight[0]                        # (16,)
        b = model.classifier.bias[0].item()

        flat = maps.flatten(1)                                # (16, 256)
        peak, idx = flat.max(dim=1)                           # strongest response per filter
        ys, xs = (idx // maps.shape[2]).float(), (idx % maps.shape[2]).float()
        votes = (w * peak)                                    # each filter's vote
        score = votes.sum().item() + b
        prob = torch.sigmoid(torch.tensor(score)).item()

        # class activation map: weight every feature map by its output weight
        cam = (w[:, None, None] * maps).sum(0)                # (16 x 16), +tank / -not tank
        H, W = img.shape[1:]
        cam_up = F.interpolate(cam[None, None], size=(H, W), mode="bilinear",
                               align_corners=False)[0, 0]

    scale = H / maps.shape[1]                                 # feature-map cell -> pixels
    return {
        "image": img.permute(1, 2, 0).numpy(),
        "conv1": conv1[0].numpy(),
        "maps": maps.numpy(),
        "cam": cam_up.numpy(),
        "votes": votes.numpy(),
        "peak_xy": torch.stack([(xs + 0.5) * scale, (ys + 0.5) * scale], 1).numpy(),
        "bias": b,
        "score": score,
        "prob": prob,
        "pred": 1 if score > 0 else 0,
    }


def _overlay(ax, image, heat, rgb):
    """Draw the image, then paint `heat` (0..1) on top in one color.
    Low values stay see-through so only the important spots are colored."""
    ax.imshow(image)
    layer = np.zeros(heat.shape + (4,))
    layer[..., :3] = rgb
    layer[..., 3] = np.clip(heat, 0, 1) ** 1.8 * 0.9
    ax.imshow(layer)


def _evidence(cam, positive=True):
    """Keep only one sign of the CAM, normalized to 0..1 for display."""
    part = np.clip(cam if positive else -cam, 0, None)
    return part / part.max() if part.max() > 0 else part


# ---------------------------------------------------------------- picture 1
def explain_image(model, img, name, true_label=None, out_dir=OUT_DIR, verbose=True):
    """Make the 5-panel explanation picture for one image. Returns the saved path."""
    r = analyze(model, img)
    if verbose:
        tank_votes = r["votes"][r["votes"] > 0].sum()
        not_votes = r["votes"][r["votes"] < 0].sum()
        print(f"  Evidence: TANK filters +{tank_votes:.2f} | NOT-TANK filters {not_votes:.2f} | "
              f"bias {r['bias']:+.2f}  => score {r['score']:+.2f}")
    plt = _plt()
    if plt is None:
        return None
    os.makedirs(out_dir, exist_ok=True)

    label = "TANK" if r["pred"] else "NOT TANK"
    conf = r["prob"] if r["pred"] else 1 - r["prob"]
    title = f"{name}:  predicted {label} ({conf:.0%} confident)"
    if true_label is not None:
        title += "  -  " + ("correct" if true_label == r["pred"] else "WRONG")

    fig = plt.figure(figsize=(16, 4.2))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.4])
    ax = [fig.add_subplot(gs[0, i]) for i in range(5)]

    ax[0].imshow(r["image"]); ax[0].set_title("What the CNN gets (64x64)")

    _overlay(ax[1], r["image"], _evidence(r["cam"], True), (1, 0, 0))
    ax[1].set_title("Evidence FOR tank (red)")

    _overlay(ax[2], r["image"], _evidence(r["cam"], False), (0, 0.3, 1))
    ax[2].set_title("Evidence for NOT tank (blue)")

    # where each of the 16 filters had its single strongest response
    ax[3].imshow(r["image"])
    v = r["votes"]
    size = 40 + 600 * np.abs(v) / (np.abs(v).max() + 1e-8)
    colors = ["red" if s > 0 else "blue" for s in v]
    ax[3].scatter(r["peak_xy"][:, 0], r["peak_xy"][:, 1], s=size, c=colors,
                  alpha=0.55, edgecolors="white", linewidths=1)
    for i, (px, py) in enumerate(r["peak_xy"]):
        ax[3].text(px, py, str(i + 1), color="white", fontsize=7, ha="center", va="center")
    ax[3].set_title("Where each filter fired\n(size = strength of vote)")

    for a in ax[:4]:
        a.axis("off")

    order = np.arange(len(v))
    ax[4].barh(order + 1, v, color=colors)
    ax[4].axvline(0, color="black", lw=0.8)
    ax[4].invert_yaxis()
    ax[4].set_yticks(order + 1)
    ax[4].set_ylabel("Filter #")
    ax[4].set_xlabel("vote  (<- NOT TANK  |  TANK ->)")
    ax[4].set_title(f"Filter votes: sum {v.sum():+.2f} + bias {r['bias']:+.2f} = {r['score']:+.2f}")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    safe = os.path.splitext(os.path.basename(name))[0]
    path = os.path.join(out_dir, f"explain_{safe}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- picture 2
def test_grid(model, test_split, out_dir=OUT_DIR):
    """Heatmap for the test images (up to 12): image on top, combined evidence below."""
    plt = _plt()
    if plt is None:
        return None
    os.makedirs(out_dir, exist_ok=True)
    # at most 12 images, 6 per row; take them round-robin across source photos
    # (names like T001__03.png) so every test photo is shown
    groups = {}
    for s in test_split:
        groups.setdefault(s[2].split("__")[0], []).append(s)
    items, queues = [], list(groups.values())
    while queues and len(items) < 12:
        items += [q.pop(0) for q in queues][:12 - len(items)]
        queues = [q for q in queues if q]
    cols = min(6, len(items))
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(2 * rows, cols, figsize=(2.6 * cols, 5.6 * rows), squeeze=False)
    for a in axes.flat:
        a.axis("off")
    for k, (img, label, name) in enumerate(items):
        r = analyze(model, img)
        ok = r["pred"] == label
        top, bot = axes[2 * (k // cols), k % cols], axes[2 * (k // cols) + 1, k % cols]
        top.imshow(r["image"])
        top.set_title(f"{name}\ntrue: {'TANK' if label else 'NOT TANK'}", fontsize=8)
        lim = np.abs(r["cam"]).max() + 1e-8
        _overlay(bot, r["image"], np.clip(r["cam"], 0, None) / lim, (1, 0, 0))
        bot.imshow(np.dstack([np.zeros_like(r["cam"])] * 2 + [np.ones_like(r["cam"])]
                             + [(np.clip(-r["cam"], 0, None) / lim) ** 1.8 * 0.9]))
        bot.set_title(f"pred: {'TANK' if r['pred'] else 'NOT TANK'} ({'right' if ok else 'WRONG'})",
                      fontsize=9, color="green" if ok else "red", fontweight="bold")
    fig.suptitle("Test images - red = evidence for TANK, blue = evidence for NOT TANK", fontsize=12)
    fig.tight_layout()
    path = os.path.join(out_dir, "test_heatmaps.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- picture 3
def filters_and_maps(model, img, name="example", out_dir=OUT_DIR):
    """Learned conv1 filters, plus what layer 1 and layer 2 'see' in one image."""
    plt = _plt()
    if plt is None:
        return None
    os.makedirs(out_dir, exist_ok=True)
    r = analyze(model, img)
    k = model.features[0].weight.detach().numpy()          # (8, 3, 5, 5)
    w = model.classifier.weight[0].detach().numpy()

    fig = plt.figure(figsize=(16, 8.5))
    gs = fig.add_gridspec(4, 16, height_ratios=[1, 1, 1, 1])

    # row 0: the 8 learned 5x5 RGB filters (stretched to 0..1 so they're visible)
    for i in range(8):
        a = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        f = k[i].transpose(1, 2, 0)
        f = (f - f.min()) / (f.max() - f.min() + 1e-8)
        a.imshow(f, interpolation="nearest")
        a.set_title(f"conv1 filter {i + 1}", fontsize=8)
        a.axis("off")

    # row 1: layer-1 feature maps (8 x 32 x 32): simple edges / colors
    for i in range(8):
        a = fig.add_subplot(gs[1, 2 * i:2 * i + 2])
        a.imshow(r["conv1"][i], cmap="magma")
        a.set_title(f"layer 1 map {i + 1}", fontsize=8)
        a.axis("off")

    # rows 2-3: layer-2 feature maps (16 x 16 x 16): bigger shapes, colored by vote
    for i in range(16):
        a = fig.add_subplot(gs[2 + i // 8, 2 * (i % 8):2 * (i % 8) + 2])
        a.imshow(r["maps"][i], cmap="Reds" if w[i] > 0 else "Blues")
        a.set_title(f"layer 2 map {i + 1} ({'tank' if w[i] > 0 else 'not tank'})",
                    fontsize=8, color="red" if w[i] > 0 else "blue")
        a.axis("off")

    fig.suptitle(f"What each layer sees in {name}  "
                 "(row 1: learned 5x5 filters | row 2: layer-1 outputs | rows 3-4: layer-2 outputs)",
                 fontsize=12)
    fig.tight_layout()
    path = os.path.join(out_dir, "filters.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- standalone
def main():
    import argparse
    import tank_cnn

    ap = argparse.ArgumentParser(description="Show what the Tank CNN looks at")
    ap.add_argument("image", help="path to an image")
    ap.add_argument("--filters", action="store_true", help="also draw filters + feature maps")
    ap.add_argument("--model", default="tank_cnn.pt", help="saved model (e.g. tank_cnn_real.pt)")
    args = ap.parse_args()
    model = tank_cnn.load_model(args.model)        # also restores the training image size
    img = tank_cnn.load_image(args.image)
    p = explain_image(model, img, os.path.basename(args.image))
    if p:
        print(f"Saved {p}")
    if args.filters:
        p = filters_and_maps(model, img, os.path.basename(args.image))
        if p:
            print(f"Saved {p}")


if __name__ == "__main__":
    main()

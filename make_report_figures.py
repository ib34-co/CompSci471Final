"""
make_report_figures.py
----------------------
Re-runs the experiments behind the final presentation and saves every chart to
report_figures/ (plus results.json with the numbers).

  1. Final CNN on the cartoon data (same settings as tank_cnn.py)  -> loss curve
  2. First version (1024-input output layer, no flips)             -> overfitting loss curve
  3. ROC curves: cartoon test set, 200 NEW cartoon images, real photos
     + precision/recall at several thresholds
     + BASELINE: logistic regression on raw pixels (no convolution), same data
  4. Seed sweep: test accuracy for 10 different random splits
  5. Real photos: per-photo P(tank)

Usage:  python make_report_figures.py      (takes a few minutes on a CPU)
"""

import json
import os
import random
import shutil
import subprocess
import sys

import numpy as np
import torch
import torch.nn as nn

import logging
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt

import tank_cnn
import evaluate_real

OUT = "report_figures"
os.makedirs(OUT, exist_ok=True)

# ---- chart style: colorblind-checked palette, thin marks, quiet axes ----
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Carlito", "Calibri", "DejaVu Sans"],
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 13,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2.2, "figure.dpi": 100,
})


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def train_quiet(model, train_s, val_s, epochs, lr, batch=4, flip=True, keep_best=True):
    """Same loop as tank_cnn.train, without printing; returns history."""
    x_tr, y_tr = tank_cnn.to_tensors(train_s)
    x_va, y_va = tank_cnn.to_tensors(val_s)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, best, best_state = [], float("inf"), None
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr)); tot = 0.0
        for i in range(0, len(x_tr), batch):
            idx = perm[i:i + batch]
            xb = x_tr[idx].clone()
            if flip:
                f = torch.rand(len(idx)) < 0.5
                xb[f] = torch.flip(xb[f], dims=[3])
            opt.zero_grad()
            loss = loss_fn(model(xb), y_tr[idx]); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            vl = loss_fn(model(x_va), y_va).item()
        hist.append((ep, tot / len(x_tr), vl))
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    if keep_best:
        model.load_state_dict(best_state)
    return hist


def probs(model, samples):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.stack([s[0] for s in samples]))).numpy()


def accuracy(model, samples):
    p = probs(model, samples)
    return float(np.mean((p > 0.5) == np.array([s[1] for s in samples])))


def roc(labels, scores):
    """ROC points + AUC (ties handled by grouping equal scores)."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    P, N = labels.sum(), len(labels) - labels.sum()
    tpr, fpr = [0.0], [0.0]
    for t in sorted(set(scores), reverse=True):
        pred = scores >= t
        tpr.append((pred & (labels == 1)).sum() / P)
        fpr.append((pred & (labels == 0)).sum() / N)
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return np.array(fpr), np.array(tpr), auc


class PixelBaseline(nn.Module):
    """BASELINE (no convolution): logistic regression on the raw pixels.
    Every one of the 3x64x64 = 12,288 pixel values gets its own weight."""
    def __init__(self, size=64):
        super().__init__()
        self.linear = nn.Linear(3 * size * size, 1)

    def forward(self, x):
        return self.linear(torch.flatten(x, 1)).squeeze(1)


def pr_and_thresholds(labels, scores, thresholds=(0.5, 0.8, 0.95)):
    """Precision-recall curve points + a table of chosen thresholds."""
    labels, scores = np.asarray(labels), np.asarray(scores)
    prec, rec = [], []
    for t in sorted(set(scores), reverse=True):
        pred = scores >= t
        tp = (pred & (labels == 1)).sum()
        prec.append(tp / pred.sum()); rec.append(tp / labels.sum())
    table = []
    for t in thresholds:
        pred = scores >= t
        tp = int((pred & (labels == 1)).sum()); fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        table.append({"threshold": t, "precision": tp / max(tp + fp, 1), "recall": tp / labels.sum(),
                      "TP": tp, "FP": fp, "FN": fn})
    return {"precision": [float(p) for p in prec], "recall": [float(r) for r in rec]}, table


class FirstVersionCNN(tank_cnn.TankCNN):
    """Our first attempt: same conv blocks, but the 16x8x8 maps are flattened into a
    1,024-input output layer (no global max pooling)."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(*list(self.features)[:6])   # drop global pool
        self.classifier = nn.Linear(16 * 8 * 8, 1)


def loss_chart(hist, title, path, note=None, best_epoch=None):
    ep = [h[0] for h in hist]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ep, [h[1] for h in hist], color=BLUE, label="Training loss")
    ax.plot(ep, [h[2] for h in hist], color=ORANGE, label="Validation loss")
    if best_epoch:
        ax.axvline(best_epoch, color=GRAY, lw=1.2, ls="--")
        ax.text(best_epoch - 1, ax.get_ylim()[1] * 0.55, f"weights kept\n(epoch {best_epoch},\nlowest val. loss)",
                color=INK2, fontsize=11.5, ha="right")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Binary cross-entropy loss")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right")
    if note:
        ax.text(0.99, 0.62, note, transform=ax.transAxes, ha="right", color=INK2, fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    R = {}
    # ------------------------------------------------ 1. final model (identical to tank_cnn.py)
    seed_all(471)
    samples = tank_cnn.load_dataset("data")
    train_s, val_s, test_s = tank_cnn.split_dataset(samples)
    model = tank_cnn.TankCNN()
    hist = train_quiet(model, train_s, val_s, epochs=60, lr=0.005)
    best_ep = min(hist, key=lambda h: h[2])[0]
    R["final"] = {"test_acc": accuracy(model, test_s), "best_epoch": best_ep,
                  "best_val_loss": min(h[2] for h in hist),
                  "final_train_loss": hist[-1][1], "final_val_loss": hist[-1][2]}
    R["hist_final"] = hist
    loss_chart(hist, "Final CNN: training vs. validation loss",
               f"{OUT}/loss_final.png", best_epoch=best_ep)

    # ------------------------------------------------ 2. first version (overfit)
    seed_all(471)
    tr1, va1, te1 = tank_cnn.split_dataset(tank_cnn.load_dataset("data"))
    m1 = FirstVersionCNN()
    h1 = train_quiet(m1, tr1, va1, epochs=30, lr=0.001, flip=False)
    R["first_version"] = {"test_acc": accuracy(m1, te1),
                          "params": sum(p.numel() for p in m1.parameters()),
                          "final_train_loss": h1[-1][1], "final_val_loss": h1[-1][2]}
    R["hist_first"] = h1
    loss_chart(h1, "First version (1,024-input output layer): overfitting",
               f"{OUT}/loss_first_version.png",
               note="training loss falls, validation loss rises\n= memorizing, not learning")

    # ------------------------------------------------ 3. ROC curves
    tmp = os.path.join(OUT, "_fresh_cartoons")
    if os.path.isdir(tmp):
        shutil.rmtree(tmp)
    subprocess.run([sys.executable, "generate_dataset.py", "--out", tmp,
                    "--per-class", "100", "--seed", "999"], check=True, capture_output=True)
    fresh = tank_cnn.load_dataset(tmp)
    shutil.rmtree(tmp)
    real, info = evaluate_real.load_real_photos(size=tank_cnn.IMG_SIZE)

    curves = []
    for name, s, color in (("Cartoon test set (6 images)", test_s, BLUE),
                           ("200 new cartoon images", fresh, AQUA),
                           (f"Real photos ({len(real)})", real, ORANGE)):
        if not s:
            continue
        p = probs(model, s); y = [x[1] for x in s]
        fpr, tpr, auc = roc(y, p)
        curves.append((name, fpr, tpr, auc, color))
        R.setdefault("roc_auc", {})[name] = auc
        R.setdefault("roc_points", {})[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
        R.setdefault("accuracy", {})[name] = float(np.mean((p > 0.5) == np.array(y)))

    def roc_chart(sel, path, title):
        fig, ax = plt.subplots(figsize=(6.2, 6.8))
        ax.plot([0, 1], [0, 1], color=GRAY, lw=1.2, ls="--")
        ax.text(0.62, 0.53, "random guess", color=INK2, rotation=40, fontsize=11)
        for name, fpr, tpr, auc, color in sel:
            ax.step(fpr, tpr, where="post", color=color, lw=2.6, label=f"{name}: AUC = {auc:.2f}",
                    clip_on=False, zorder=3)
            if auc < 0.5:
                ax.annotate("real photos: every tank scored\nlower than every Bradley",
                            xy=(0.75, 0.0), xytext=(0.42, 0.2), color=INK, fontsize=11,
                            arrowprops=dict(arrowstyle="->", color=INK2))
        ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04)
        ax.set_xlabel("False positive rate (non-tanks called tanks)")
        ax.set_ylabel("True positive rate (tanks found)")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=11.5)
        ax.set_aspect("equal")
        fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)

    roc_chart([c for c in curves if "cartoon" in c[0].lower()], f"{OUT}/roc_cartoon.png",
              "ROC: cartoon images")
    roc_chart(curves, f"{OUT}/roc_all.png", "ROC: cartoon vs. real photos")

    # per-photo probabilities on the real photos
    if real:
        p = probs(model, real)
        R["real_photos"] = [{"id": d["id"], "class": d["class"], "view": d["view"],
                             "p_tank": float(pp), "truth": "TANK" if s[1] else "NOT TANK"}
                            for d, s, pp in zip(info, real, p)]
        fig, ax = plt.subplots(figsize=(8, 1.9 + 0.62 * len(real)))
        names = [f"{s[2].replace('_', ' ')}  ({'tank' if s[1] else d['class'].upper()})"
                 for s, d in zip(real, info)]
        cols = [BLUE if s[1] else ORANGE for s in real]
        ax.barh(range(len(real)), p, color=cols, height=0.55)
        ax.axvline(0.5, color=INK2, lw=1.2, ls="--")
        ax.text(0.51, -0.62, "decision line (0.5)", color=INK2, fontsize=11)
        for i, v in enumerate(p):
            ax.text(min(v + 0.015, 0.9), i, f"{v:.2f}", va="center", color=INK, fontsize=12)
        ax.set_yticks(range(len(real))); ax.set_yticklabels(names)
        ax.set_ylim(len(real) - 0.5, -0.9); ax.set_xlim(0, 1); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Model's P(tank)")
        ax.set_title("Real photos: what the cartoon-trained model said", loc="left",
                     fontweight="bold")
        from matplotlib.patches import Patch
        ax.legend(handles=[Patch(color=BLUE, label="actually a tank"),
                           Patch(color=ORANGE, label="actually NOT a tank")],
                  loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=11)
        fig.tight_layout(); fig.savefig(f"{OUT}/real_probabilities.png", dpi=200); plt.close(fig)

    # precision / recall trade-off on the 200 new cartoons (false positives matter for ISR)
    pf = probs(model, fresh); yf = [x[1] for x in fresh]
    R["pr_points"], R["thresholds"] = pr_and_thresholds(yf, pf)

    # ------------------------------------------------ 3b. BASELINE: pixel logistic regression
    seed_all(471)
    trb, vab, teb = tank_cnn.split_dataset(tank_cnn.load_dataset("data"))
    base = PixelBaseline()
    train_quiet(base, trb, vab, epochs=60, lr=0.001)
    pb = probs(base, fresh)
    R["baseline"] = {"name": "Logistic regression on raw pixels (no convolution)",
                     "params": sum(p.numel() for p in base.parameters()),
                     "test_acc": accuracy(base, teb), "fresh_acc": accuracy(base, fresh),
                     "fresh_auc": roc(yf, pb)[2],
                     "real_acc": accuracy(base, real) if real else None,
                     "real_auc": roc([x[1] for x in real], probs(base, real))[2] if real else None}
    base_seeds = []
    for s_ in range(1, 11):
        seed_all(s_)
        tr, va, te = tank_cnn.split_dataset(tank_cnn.load_dataset("data"))
        b = PixelBaseline(); train_quiet(b, tr, va, epochs=60, lr=0.001)
        base_seeds.append(accuracy(b, fresh))
    R["baseline"]["fresh_acc_seed_mean"] = float(np.mean(base_seeds))
    print("baseline:", R["baseline"])

    # ------------------------------------------------ 4. seed sweep
    sweep = []
    for s in range(1, 11):
        seed_all(s)
        tr, va, te = tank_cnn.split_dataset(tank_cnn.load_dataset("data"))
        m = tank_cnn.TankCNN()
        train_quiet(m, tr, va, epochs=60, lr=0.005)
        sweep.append((s, accuracy(m, te), accuracy(m, fresh)))
        print(f"  seed {s}: test {sweep[-1][1]:.0%}  new cartoons {sweep[-1][2]:.0%}")
    R["seed_sweep"] = [{"seed": s, "test_acc": a, "fresh_acc": f} for s, a, f in sweep]
    R["baseline"]["fresh_acc_seeds"] = base_seeds
    fig, ax = plt.subplots(figsize=(8, 4.4))
    xs = np.arange(len(sweep))
    ax.bar(xs - 0.2, [a * 100 for _, a, _ in sweep], 0.38, color=BLUE, label="6-image test set")
    ax.bar(xs + 0.2, [f * 100 for _, _, f in sweep], 0.38, color=AQUA, label="200 new cartoon images")
    ax.axhline(50, color=GRAY, lw=1.2, ls="--")
    ax.text(-0.75, 51.5, "coin flip", color=INK2, ha="left", fontsize=11)
    ax.set_xticks(xs); ax.set_xticklabels([str(s) for s, _, _ in sweep])
    ax.set_xlabel("Random seed (different split + starting weights)")
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 105); ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.8, len(sweep) - 0.4)
    ax.set_title("Same model, 10 random seeds", loc="left", fontweight="bold", pad=30)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/seed_sweep.png", dpi=200); plt.close(fig)

    # final model's confusion matrices (numbers for the slides)
    def cm(model, s):
        p = probs(model, s) > 0.5; y = np.array([x[1] for x in s]) == 1
        return {"TP": int((p & y).sum()), "FN": int((~p & y).sum()),
                "FP": int((p & ~y).sum()), "TN": int((~p & ~y).sum())}
    R["cm_test"] = cm(model, test_s)
    R["cm_fresh"] = cm(model, fresh)
    if real:
        R["cm_real"] = cm(model, real)

    json.dump(R, open(f"{OUT}/results.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in R.items()
                      if k not in ("seed_sweep", "hist_final", "hist_first", "roc_points")}, indent=2))


if __name__ == "__main__":
    main()

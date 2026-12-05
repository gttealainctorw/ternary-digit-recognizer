"""
Draws the paper figures (paper/figures/*.pdf) from the code and data of this
repository. Usage, from the project root:

    python paper/figures.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import camera_sim                              # noqa: E402
import preprocess as pp                        # noqa: E402
from data import mnist                         # noqa: E402
from photos import camera_set, read_capture    # noqa: E402
from ternary_net import infer                  # noqa: E402

OUT = ROOT / "paper" / "figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 8, "figure.dpi": 150})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def stages():
    """Camera frame → flat background → Otsu → cleaned ink → 14 × 14 input."""
    img = read_capture((ROOT / "data" / "camera" / "dev" / "9_far_blobs.txt").read_text(encoding="utf-8"))
    flat = pp.flatten(pp.smooth(255 - img.astype(np.int32)))
    t = pp.otsu_threshold(np.bincount(flat.ravel(), minlength=256))
    raw_ink = flat > t
    ink = pp.digit_ink(img, light_ink=False)
    x = pp.preprocess(img, light_ink=False)
    panels = [(img, 255), (255 - flat, 255), (~raw_ink, 1), (~ink, 1), (x, 4)]
    titles = ["(a) camera", "(b) flat background", "(c) Otsu", "(d) cleanup", "(e) 14×14"]
    fig, axes = plt.subplots(1, 5, figsize=(7.0, 1.65))
    for ax, (im, vmax), title in zip(axes, panels, titles):
        ax.imshow(im, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(title); ax.axis("off")
    save(fig, "stages.pdf")


def margin():
    model = dict(np.load(ROOT / "model" / "model.npz", allow_pickle=False))
    _, _, x_test, y_test = mnist()
    rng = np.random.default_rng(2024)
    chosen = rng.choice(len(x_test), 2000, replace=False)
    photos = [camera_sim.photo(x_test[i], rng) for i in chosen]
    X = np.stack([pp.preprocess(f, light_ink=False).ravel() for f in photos])
    pred, logits = infer(model, X)
    s = np.sort(logits, 1)
    m = s[:, -1] - s[:, -2]
    correct = pred == y_test[chosen]
    thresholds = np.arange(0, 3001, 50)
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ax.plot(thresholds, [100 * (m >= u).mean() for u in thresholds], label="accepted")
    ax.plot(thresholds, [100 * correct[m >= u].mean() for u in thresholds], label="accuracy on accepted")
    ax.axvline(600, color="k", ls="--", lw=0.8)
    ax.set_xlabel("margin threshold $m_0$"); ax.set_ylabel("%"); ax.set_ylim(40, 101)
    ax.legend(loc="lower left", frameon=False); ax.grid(alpha=0.3)
    save(fig, "margin.pdf")


def four_vs_nine():
    model = dict(np.load(ROOT / "model" / "model.npz", allow_pickle=False))
    photos, y = camera_set("sheet_b")
    X = np.stack([pp.preprocess(f, light_ink=False).ravel() for f in photos])
    pred, logits = infer(model, X)
    s = np.sort(logits, 1)
    m = s[:, -1] - s[:, -2]
    most_confident = lambda cond: np.flatnonzero(cond)[np.argmax(m[cond])]
    picks = [most_confident((y == 4) & (pred == 4)), most_confident((y == 4) & (pred == 9)),
             most_confident((y == 9) & (pred == 9))]
    fig, axes = plt.subplots(2, 3, figsize=(3.4, 2.4))
    for k, (i, title) in enumerate(zip(picks, ["open 4 → 4", "closed 4 → 9", "9 → 9"])):
        axes[0, k].imshow(photos[i], cmap="gray", vmin=0, vmax=255); axes[0, k].set_title(title)
        axes[1, k].imshow(X[i].reshape(14, 14), cmap="gray", vmin=0, vmax=4, interpolation="nearest")
    for ax in axes.ravel():
        ax.axis("off")
    save(fig, "four_nine.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    stages()
    margin()
    four_vs_nine()
    print("figures in", OUT)

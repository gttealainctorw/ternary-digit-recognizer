"""
Simulates what the camera will see: MNIST test digits as a dark stroke on
paper, in a 96 × 96 image with variable size and position, uneven lighting and
sensor noise.

It serves two purposes:
  * measure the algorithm's accuracy in conditions close to the real ones, and
    check that a sheet without a digit is recognized as empty;
  * generate c/test_camera.bin and c/test_empty.bin to check that the C code
    matches Python also on large images with dark ink.

Usage: python python/camera_sim.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from augment import perturb, rotate_scale             # noqa: E402
from data import mnist                                # noqa: E402
from preprocess import preprocess                     # noqa: E402
from ternary_net import infer                         # noqa: E402
from train import write_vectors                       # noqa: E402

SIZE = 96


def photo(digit, rng):
    """Turns a 28 × 28 digit (light ink) into a 96 × 96 'photo' (dark ink)."""
    scale = rng.uniform(1.6, 3.0)                      # the digit spans ~30 to ~60 pixels
    side = int(round(28 * scale))
    big = rotate_scale(np.pad(digit, (0, 0)), 0.0, 1.0)
    idx = np.minimum((np.arange(side) / scale).astype(int), 27)
    big = perturb(big, rng)[idx][:, idx].astype(np.float32) / 255
    y0, x0 = rng.integers(0, SIZE - side + 1, 2)
    ink = np.zeros((SIZE, SIZE), np.float32)
    ink[y0:y0 + side, x0:x0 + side] = big
    yy, xx = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    paper = rng.uniform(150, 230) + rng.uniform(-40, 40) * (yy - 0.5) + rng.uniform(-40, 40) * (xx - 0.5)
    stroke = rng.uniform(20, 90)
    img = paper * (1 - ink) + stroke * ink + rng.normal(0, rng.uniform(2, 10), (SIZE, SIZE))
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def main(n=2000):
    rng = np.random.default_rng(2024)
    _, _, x_test, y_test = mnist()
    model = dict(np.load(ROOT / "model" / "model.npz", allow_pickle=False))
    chosen = rng.choice(len(x_test), n, replace=False)
    photos = np.stack([photo(x_test[i], rng) for i in chosen])
    labels = y_test[chosen]
    inputs = np.stack([preprocess(f, light_ink=False).ravel() for f in photos])
    pred, _ = infer(model, inputs)
    print(f"Accuracy on {n} simulated {SIZE}×{SIZE} photos: {(pred == labels).mean():.4f}")
    write_vectors(ROOT / "c" / "test_camera.bin", photos, labels, inputs, pred, light_ink=False)

    # Sheets without a digit (same lighting and noise): they must give an empty input.
    empty = np.stack([photo(np.zeros((28, 28), np.uint8), rng) for _ in range(n // 10)])
    inputs = np.stack([preprocess(f, light_ink=False).ravel() for f in empty])
    detected = (inputs.sum(1) == 0).mean()
    print(f"Empty sheets recognized as empty: {detected:.4f} of {len(empty)}")
    pred, _ = infer(model, inputs)
    write_vectors(ROOT / "c" / "test_empty.bin", empty, np.full(len(empty), 10), inputs, pred, light_ink=False)


if __name__ == "__main__":
    main()

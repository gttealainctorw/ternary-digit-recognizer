"""
Access to MNIST.

* mnist(): the original images (downloaded the first time).
* mnist_14(): the 70 000 images already preprocessed to 14 × 14 (values 0..4).
  Preprocessing them in Python takes about a minute, so the result is cached in
  data/cache/mnist_14.npz. If you change python/preprocess.py, delete that
  folder to rebuild it.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
CACHE = ROOT / "data" / "cache" / "mnist_14.npz"


def mnist():
    """Returns (x_train, y_train, x_test, y_test) with the 28 × 28 images as uint8."""
    from download_mnist import download
    d = np.load(download(), allow_pickle=False)
    return d["x_train"], d["y_train"], d["x_test"], d["y_test"]


def mnist_14():
    """Returns (X_train, y_train, X_test, y_test) with the network inputs: (n, 196) uint8, values 0..4."""
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=False)
        return d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    from train import prepare
    x_train, y_train, x_test, y_test = mnist()
    X_train, X_test = prepare(x_train), prepare(x_test)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
    return X_train, y_train, X_test, y_test

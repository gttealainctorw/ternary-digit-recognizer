"""
Downloads MNIST (Keras .npz format) to data/mnist.npz and checks its SHA-256.

Usage (from the project root):
    python tools/download_mnist.py

The file is about 11 MB and contains x_train (60 000 × 28 × 28), y_train,
x_test (10 000 × 28 × 28) and y_test. If it already exists with the right
hash, it is not downloaded again.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SHA256 = "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
TARGET = Path(__file__).resolve().parent.parent / "data" / "mnist.npz"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(target=TARGET):
    if target.exists() and sha256(target) == SHA256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, partial)
    if sha256(partial) != SHA256:
        partial.unlink()
        sys.exit("SHA-256 mismatch: the downloaded file is not the expected one.")
    partial.replace(target)
    print(f"Done: {target}")
    return target


if __name__ == "__main__":
    download()

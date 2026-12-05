"""
Real photos from the XIAO camera: reading and augmentation.

Captures are stored as text: a line 'IMG width height', one image row per line
in hexadecimal (2 digits per pixel) and 'END' at the end. This is how the
arduino/digit_camera sketch sends them and how tools/camera_viewer.py saves them.

Camera frames live in data/camera/:
    dev/      frames captured while developing the algorithm (used to make decisions)
    sheet_a/  a sheet written for training experiments
    sheet_b/  a sheet written separately, used ONLY to measure
The first character of each file name is the digit.
"""
from pathlib import Path

import numpy as np

from augment import change_thickness, rotate_scale

ROOT = Path(__file__).resolve().parent.parent
CAMERA = ROOT / "data" / "camera"
PAD = 24           # paper pixels added around the photo before rotating (to avoid empty corners)


def read_capture(text):
    """Returns the image (uint8) of the first complete 'IMG w h' ... 'END' block in the text, or None.

    The block may come alone (as the viewer saves it) or in the middle of a
    serial-monitor log, with other lines before and after."""
    lines = [l.strip() for l in text.splitlines()]
    start = next((k for k, l in enumerate(lines) if l.startswith("IMG ")), None)
    if start is None:
        return None
    width, height = map(int, lines[start].split()[1:3])
    rows = lines[start + 1:start + 1 + height]
    if (len(rows) != height or any(len(r) != 2 * width for r in rows)
            or len(lines) <= start + 1 + height or lines[start + 1 + height] != "END"):
        return None
    return np.array([list(bytes.fromhex(r)) for r in rows], np.uint8)


def camera_set(name):
    """Photos and labels of data/camera/<name> ('dev', 'sheet_a' or 'sheet_b')."""
    paths = sorted((CAMERA / name).glob("*.txt"))
    photos = [read_capture(p.read_text(encoding="utf-8")) for p in paths]
    return photos, np.array([int(p.name[0]) for p in paths])


def perturb_photo(img, rng):
    """Rotation of ±12°, scale 0.85–1.15 and thickness −1/0/+1 of a photo (dark ink on paper).

    It works on the inverted photo (light ink), like MNIST. Before rotating, the
    photo is extended by repeating its border, so the corners that come in are
    paper and not black; afterwards it is cropped back to its original size."""
    h, w = img.shape
    v = np.pad(255 - img, PAD, mode="edge")
    v = rotate_scale(v, rng.uniform(-0.21, 0.21), rng.uniform(0.85, 1.15))
    v = change_thickness(v, rng.choice([-1, 0, 0, 1]))
    return (255 - v[PAD:PAD + h, PAD:PAD + w]).astype(np.uint8)

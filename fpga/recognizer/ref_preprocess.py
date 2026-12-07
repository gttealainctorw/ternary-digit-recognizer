"""
Reference for the FPGA preprocessing (preprocess.vhd), built from the functions
of python/preprocess.py: what must come out for each 116 x 116 image.

It also works as a program: it writes sim/image_pp.txt for the testbench and
counts how often Otsu with exact integers (like the FPGA) picks a different
threshold than Otsu in double precision (like Python and C).

Usage (from the repository root):  python fpga/recognizer/ref_preprocess.py
"""
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
import preprocess as pp  # noqa: E402
from photos import CAMERA, read_capture  # noqa: E402

HERE = Path(__file__).resolve().parent
SIDE = 116


def exact_otsu(hist):
    """Like pp.otsu_threshold, but comparing num^2/(w0 w1) crosswise with integers (like the FPGA)."""
    N = int(hist.sum())
    S = int(np.dot(np.arange(256), hist))
    w0 = s0 = 0
    best, t_best = None, 0
    for t in range(256):
        w0 += int(hist[t])
        s0 += t * int(hist[t])
        w1 = N - w0
        if w0 == 0 or w1 == 0:
            continue
        n2, d = (s0 * N - S * w0) ** 2, w0 * w1
        if best is None or n2 * best[1] > best[0] * d:
            best, t_best = (n2, d), t
    return t_best


def reference(img, t_used):
    """img: 116 x 116 uint8 (dark ink). t_used: threshold of the previous frame."""
    v = 255 - img.astype(np.int32)
    s = pp.smooth(v)
    f = pp.flatten(s)
    hist = np.bincount(f.ravel(), minlength=256)
    t = exact_otsu(hist)
    mask = (f > t_used).ravel()
    return {
        "s": s, "f": f,
        "t": t,
        "t_python": pp.otsu_threshold(hist),
        "contrast": bool(pp.has_contrast(hist, t)),
        "crc_s": zlib.crc32(s.astype(np.uint8).tobytes()),
        "crc_f": zlib.crc32(f.astype(np.uint8).tobytes()),
        "mask": np.packbits(mask, bitorder="little").tobytes(),
        "n_ink": int(mask.sum()),
    }


def images():
    """Real 116 x 116 XIAO captures from data/camera and a few extreme cases."""
    items = []
    for path in sorted(CAMERA.rglob("*.txt")):
        img = read_capture(path.read_text(errors="replace"))
        if img is not None and img.shape == (SIDE, SIDE):
            items.append((path.relative_to(ROOT).as_posix(), img))
    r = np.random.default_rng(1)
    items += [
        ("synthetic/white", np.full((SIDE, SIDE), 255, np.uint8)),
        ("synthetic/black", np.zeros((SIDE, SIDE), np.uint8)),
        ("synthetic/noise", r.integers(0, 256, (SIDE, SIDE)).astype(np.uint8)),
        ("synthetic/gradient", np.add.outer(np.arange(SIDE), np.arange(SIDE)).astype(np.uint8)),
    ]
    return items


def main():
    items = images()
    print(f"{len(items)} images of {SIDE} x {SIDE}")
    differ = [n for n, img in items
              if (lambda h: exact_otsu(h) != pp.otsu_threshold(h))(
                  np.bincount(pp.flatten(pp.smooth(255 - img.astype(np.int32))).ravel(), minlength=256))]
    print(f"exact Otsu different from double precision: {len(differ)} {differ[:5]}")

    # Testbench vector: the first capture, twice in a row.
    name, img = items[0]
    r1 = reference(img, 255)
    r2 = reference(img, r1["t"])
    (HERE / "sim").mkdir(exist_ok=True)
    with open(HERE / "sim" / "image_pp.txt", "w") as f:
        f.write(" ".join(map(str, img.ravel())) + "\n")
        f.write(f"{r1['t']} {int(r1['contrast'])} {r1['crc_s']} {r1['crc_f']} {r1['n_ink']} {r2['n_ink']}\n")
    print(f"sim/image_pp.txt: {name}, t = {r1['t']}, contrast = {r1['contrast']}, "
          f"ink with t = {r1['t']}: {r2['n_ink']} px")


if __name__ == "__main__":
    main()

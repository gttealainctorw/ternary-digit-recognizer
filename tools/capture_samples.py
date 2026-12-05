"""
Captures labeled samples of one digit from the camera viewer.

Usage (with tools/camera_viewer.py running):

    python tools/capture_samples.py DIGIT SET SECONDS

    DIGIT    0..9, the digit being shown to the camera
    SET      sheet_a (for training) or sheet_b (for measuring); they must come
             from different sheets, written separately, for an honest measurement
    SECONDS  how long the capture lasts

While it runs, move the camera slowly from one digit of the sheet to the next.
Every time the viewer receives a new image (data/camera/latest.txt), it is saved
to data/camera/SET/ if the digit is complete (after cleanup, its ink does not
touch the image border: if it does, the digit is cut or a piece of the
neighboring digit got attached) and if its 14 × 14 input differs from the last
saved one (still frames repeat).
At the end it summarizes what the current model read in those frames.
"""
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from photos import read_capture                  # noqa: E402
from preprocess import digit_ink, preprocess     # noqa: E402
from ternary_net import infer                    # noqa: E402


def complete(img):
    """Is there digit ink, and none of it touches the image border?"""
    t = digit_ink(img, light_ink=False)
    return t.any() and not (t[0].any() or t[-1].any() or t[:, 0].any() or t[:, -1].any())


def main():
    digit, dataset, seconds = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    assert 0 <= digit <= 9 and dataset in ("sheet_a", "sheet_b")
    folder = ROOT / "data" / "camera" / dataset
    folder.mkdir(parents=True, exist_ok=True)
    model = dict(np.load(ROOT / "model" / "model.npz", allow_pickle=False))
    source = ROOT / "data" / "camera" / "latest.txt"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    prev_text, prev_input, readings, cut = None, None, [], 0
    end = time.time() + seconds
    while time.time() < end:
        time.sleep(0.25)
        text = source.read_text(encoding="utf-8")
        if text == prev_text:
            continue
        prev_text = text
        img = read_capture(text)
        if img is None:
            continue
        if not complete(img):
            cut += 1
            continue
        x = preprocess(img, light_ink=False)
        if prev_input is not None and np.array_equal(x, prev_input):
            continue
        prev_input = x
        (folder / f"{digit}_{stamp}_{len(readings):03d}.txt").write_text(text, encoding="utf-8")
        readings.append(int(infer(model, x.reshape(1, -1))[0][0]))
    c = Counter(readings)
    print(f"{len(readings)} frames of {digit} saved to {folder.relative_to(ROOT)}; "
          f"the current model read: {dict(sorted(c.items()))} ({c[digit]} correct); "
          f"{cut} frames discarded because the digit was incomplete or empty")


if __name__ == "__main__":
    main()

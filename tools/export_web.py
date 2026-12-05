"""
Exports the model and a few real camera frames for the browser demo in docs/.
Usage, from the project root:

    python tools/export_web.py

Writes docs/demo/model.json (ternary weights as a string of '-', '0', '+') and
docs/demo/frames.json (camera frames from the held-out sheet and from
development, as hexadecimal pixels; the last frame is the known failure).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from photos import read_capture      # noqa: E402

FRAMES = ["dev/0.txt", "dev/1.txt", "dev/2.txt", "dev/3.txt", "sheet_b/4_20261204_184600_000.txt",
          "dev/5_or_stroke.txt", "dev/6_04.txt", "dev/7_03.txt", "dev/8_03.txt", "sheet_b/9_20261204_184600_012.txt",
          "sheet_b/4_20261204_184600_024.txt"]          # the last one is the known failure: a closed 4


def main():
    out = ROOT / "docs" / "demo"
    out.mkdir(parents=True, exist_ok=True)
    m = dict(np.load(ROOT / "model" / "model.npz", allow_pickle=False))
    model = {"T": "".join("-0+"[v + 1] for v in m["T"].ravel()),
             "B1": m["B1"].tolist(), "W2": m["W2"].ravel().tolist(), "B2": m["B2"].tolist()}
    (out / "model.json").write_text(json.dumps(model, separators=(",", ":")), encoding="utf-8")
    frames = []
    for name in FRAMES:
        path = ROOT / "data" / "camera" / name
        img = read_capture(path.read_text(encoding="utf-8"))
        frames.append({"label": int(path.name[0]), "source": f"{path.parent.name}/{path.name}",
                       "w": img.shape[1], "h": img.shape[0], "hex": img.tobytes().hex()})
    (out / "frames.json").write_text(json.dumps(frames, separators=(",", ":")), encoding="utf-8")
    print("written", out / "model.json", "and", out / "frames.json")


if __name__ == "__main__":
    main()

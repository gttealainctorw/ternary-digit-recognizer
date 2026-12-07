"""
Tests the full FPGA preprocessing (stages 3 and 4) and the network from the
PC: sends 116 x 116 images with the B6 frame and compares the 5D answer with
Python: the intermediate values of the cleanup and the normalization
(ref_stage4.py), the 196 inputs, and the digit, margin and 10 scores of the
network.

Each image is sent twice: the mask of a frame uses the threshold of the
previous frame, so on the second send the 196 inputs must be exactly those of
preprocess.preprocess(image).

Usage (from the repository root):
    python fpga/recognizer/test_stage4.py [COM8] [number of images]
    python fpga/recognizer/test_stage4.py --vectors   (sim/vectors_top.txt for
                                                       tb_digits_fpga.vhd)
"""
import sys
import time
from pathlib import Path

import numpy as np
import serial

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
import preprocess as pp  # noqa: E402
import ternary_net as tn  # noqa: E402
from ref_preprocess import images, reference  # noqa: E402
from ref_stage4 import SIDE, normalize  # noqa: E402

BAUD = 921_600
LEN = 251
FIELDS = ("t_used", "c_used", "empty", "overflow", "n_ink", "labels", "total",
          "y0", "y1", "x0", "x1", "nh", "nw", "N", "cx", "cy")


def read_answer(p):
    r = p.read(LEN)
    if len(r) != LEN or r[0] != 0x5D:
        raise RuntimeError(f"unexpected answer ({len(r)} bytes): {r[:24].hex()}")
    if sum(r[1:-1]) & 0xFF != r[-1]:
        raise RuntimeError("wrong answer checksum")
    u16 = lambda i: int.from_bytes(r[i:i + 2], "little")
    return {
        "t_used": r[1], "t": r[2], "c_used": r[3] & 1, "empty": r[3] >> 1 & 1,
        "overflow": r[3] >> 2 & 1, "n_ink": u16(4), "labels": u16(6), "total": u16(8),
        "y0": r[10], "y1": r[11], "x0": r[12], "x1": r[13], "nh": r[14], "nw": r[15],
        "N": u16(16), "cx": r[18], "cy": r[19],
        "inputs": np.frombuffer(r[20:216], np.uint8),
        "digit": r[216], "margin": int.from_bytes(r[217:220], "little"),
        "scores": [int.from_bytes(r[220 + 3 * c:223 + 3 * c], "little", signed=True) for c in range(10)],
    }


def expected_answer(img, t_prev, c_prev, model):
    """The complete 5D answer (bytes) and the state for the next frame."""
    ref = reference(img, t_prev)
    m = np.unpackbits(np.frombuffer(ref["mask"], np.uint8),
                      bitorder="little")[:SIDE * SIDE].reshape(SIDE, SIDE).astype(bool)
    r = normalize(m, c_prev)
    pred, logits = tn.infer(model, r["inputs"][None, :].astype(np.uint8))
    order = np.sort(logits[0])
    u16 = lambda v: int(v).to_bytes(2, "little")
    body = (bytes([t_prev, ref["t"], int(c_prev) | r["empty"] << 1 | r["overflow"] << 2])
            + u16(ref["n_ink"]) + u16(r["labels"]) + u16(r["total"])
            + bytes([r["y0"], r["y1"], r["x0"], r["x1"], r["nh"], r["nw"]])
            + u16(r["N"]) + bytes([r["cx"], r["cy"]])
            + bytes(int(v) for v in r["inputs"])
            + bytes([int(pred[0])]) + int(order[-1] - order[-2]).to_bytes(3, "little")
            + b"".join(int(v).to_bytes(3, "little", signed=True) for v in logits[0]))
    resp = b"\x5D" + body + bytes([sum(body) & 0xFF])
    assert len(resp) == LEN
    return resp, (ref["t"], ref["contrast"])


def vectors(n=2):
    """For the system testbench: n images, each one twice, and the expected 5D
    answer (the FPGA starts with t = 255 and no contrast)."""
    model = dict(np.load(ROOT / "model" / "model.npz", allow_pickle=False))
    items = images()
    chosen = [items[0], items[len(items) // 2]][:n]
    state = (255, False)
    (HERE / "sim").mkdir(exist_ok=True)
    with open(HERE / "sim" / "vectors_top.txt", "w") as f:
        for name, img in chosen:
            for k in range(2):
                resp, next_state = expected_answer(img, *state, model)
                f.write(img.tobytes().hex() + "\n" + resp.hex() + "\n")
                print(f"{name} ({k + 1}): digit {resp[216]}, t_used {resp[1]}")
                state = next_state
    print(f"sim/vectors_top.txt: {2 * len(chosen)} frames")


def main():
    if sys.argv[1:2] == ["--vectors"]:
        return vectors()
    port = sys.argv[1] if len(sys.argv) > 1 else "COM8"
    items = images()
    if len(sys.argv) > 2:
        items = items[: int(sys.argv[2])]
    model = dict(np.load(ROOT / "model" / "model.npz", allow_pickle=False))
    failures = {c: 0 for c in FIELDS + ("t", "inputs", "net", "preprocess")}
    bad = []
    with serial.Serial(port, BAUD, timeout=3) as p:
        p.write(b"\xC0")                      # the FPGA ignores the XIAO during the test
        time.sleep(0.05)
        p.reset_input_buffer()
        t_prev = c_prev = None
        t0 = time.time()
        for n, (name, img) in enumerate(items):
            for k in range(2):
                p.write(b"\xB6" + img.tobytes())
                fpga = read_answer(p)
                if t_prev is None:                     # the first one depends on what came before
                    t_prev, c_prev = fpga["t_used"], fpga["c_used"]
                ref = reference(img, t_prev)
                m = np.unpackbits(np.frombuffer(ref["mask"], np.uint8),
                                  bitorder="little")[:SIDE * SIDE].reshape(SIDE, SIDE).astype(bool)
                r = normalize(m, c_prev)
                exp = dict(r, t_used=t_prev, c_used=int(c_prev), n_ink=ref["n_ink"])
                pred, logits = tn.infer(model, r["inputs"][None, :].astype(np.uint8))
                order = np.sort(logits[0])
                diff = [c for c in FIELDS if fpga[c] != exp[c]]
                if fpga["t"] != ref["t"]:
                    diff.append("t")
                if not np.array_equal(fpga["inputs"], r["inputs"]):
                    diff.append("inputs")
                if (fpga["digit"], fpga["margin"], fpga["scores"]) != \
                        (int(pred[0]), int(order[-1] - order[-2]), [int(v) for v in logits[0]]):
                    diff.append("net")
                if k == 1 and not np.array_equal(fpga["inputs"],
                                                 pp.preprocess(img, light_ink=False).ravel()):
                    diff.append("preprocess")
                for c in diff:
                    failures[c] += 1
                if diff and len(bad) < 5:
                    bad.append((name, k, diff))
                t_prev, c_prev = ref["t"], ref["contrast"]
            if (n + 1) % 50 == 0:
                print(f"  {n + 1} images, {sum(failures.values())} differences")
        dt = time.time() - t0
        p.write(b"\xC1")                      # listen to the XIAO again

    print(f"{len(items)} images, {2 * len(items)} frames "
          f"({1000 * dt / (2 * len(items)):.0f} ms per frame, almost all UART)")
    for c, v in failures.items():
        print(f"  {c:10s} different from Python: {v}")
    for m in bad:
        print("  ", m)
    sys.exit(1 if any(failures.values()) else 0)


if __name__ == "__main__":
    main()

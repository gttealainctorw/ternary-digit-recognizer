"""
Tests the FPGA preprocessing from the PC: sends 116 x 116 images (real XIAO
captures and a few extreme cases) and compares with Python the threshold, the
contrast, the CRC of s and of f, and the whole mask.

Each image is sent twice: the mask of a frame uses the threshold of the
previous frame, so on the second send it must match the mask of
preprocess.digit_ink before the blob cleanup.

Usage (from the repository root):
    python fpga/recognizer/test_preprocess.py [COM8] [number of images]
"""
import sys
import time
from pathlib import Path

import serial

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ref_preprocess import images, reference  # noqa: E402

BAUD = 921_600
LEN = 15 + 1682


def read_answer(p):
    r = p.read(LEN)
    if len(r) != LEN or r[0] != 0x5C:
        raise RuntimeError(f"unexpected answer ({len(r)} bytes): {r[:16].hex()}")
    if sum(r[1:-1]) & 0xFF != r[-1]:
        raise RuntimeError("wrong answer checksum")
    return {
        "t_used": r[1], "t": r[2], "contrast": bool(r[3]),
        "crc_s": int.from_bytes(r[4:8], "little"), "crc_f": int.from_bytes(r[8:12], "little"),
        "n_ink": int.from_bytes(r[12:14], "little"), "mask": r[14:14 + 1682],
    }


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "COM8"
    items = images()
    if len(sys.argv) > 2:
        items = items[: int(sys.argv[2])]
    fields = ("t", "contrast", "crc_s", "crc_f", "n_ink", "mask")
    failures = {c: 0 for c in fields}
    bad = []
    with serial.Serial(port, BAUD, timeout=2) as p:
        p.write(b"\xC0")                      # the FPGA ignores the XIAO during the test
        time.sleep(0.05)
        p.reset_input_buffer()
        t_prev = None
        t0 = time.time()
        for n, (name, img) in enumerate(items):
            for k in range(2):
                p.write(b"\xB5" + img.tobytes())
                fpga = read_answer(p)
                if t_prev is None:
                    t_prev = fpga["t_used"]            # the first one depends on what came before
                if fpga["t_used"] != t_prev:
                    raise RuntimeError(f"t_used {fpga['t_used']}, expected {t_prev}")
                ref = reference(img, t_prev)
                diff = [c for c in fields if fpga[c] != ref[c]]
                for c in diff:
                    failures[c] += 1
                if diff and len(bad) < 5:
                    bad.append((name, k, diff))
                t_prev = fpga["t"]
            if (n + 1) % 50 == 0:
                print(f"  {n + 1} images")
        dt = time.time() - t0
        p.write(b"\xC1")                      # listen to the XIAO again

    print(f"{len(items)} images, {2 * len(items)} frames "
          f"({1000 * dt / (2 * len(items)):.0f} ms per frame, almost all UART)")
    for c in fields:
        print(f"  {c:10s} different from Python: {failures[c]}")
    for m in bad:
        print("  ", m)
    sys.exit(1 if any(failures.values()) else 0)


if __name__ == "__main__":
    main()

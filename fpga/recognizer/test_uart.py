"""
Tests the network on the FPGA from the PC: sends the inputs of vectors.txt
(the same ones the testbench uses) over the UART and compares the digit, the
margin and the 10 scores the FPGA answers with Python's.

Usage (from the repository root):
    python fpga/recognizer/test_uart.py COM8 [number of images]
"""
import sys
import time
from pathlib import Path

import serial

HERE = Path(__file__).resolve().parent


def pack(x):
    """196 values from 0 to 4 -> 74 bytes: value i takes bits 3i..3i+2."""
    bits = 0
    for i, v in enumerate(x):
        bits |= int(v) << (3 * i)
    return bits.to_bytes(74, "little")


def frame(x):
    data = pack(x)
    return bytes([0xA5]) + data + bytes([sum(data) & 0xFF])


def read_answer(p):
    r = p.read(36)
    if len(r) != 36 or r[0] != 0x5A:
        raise RuntimeError(f"unexpected answer: {r.hex()}")
    if sum(r[1:35]) & 0xFF != r[35]:
        raise RuntimeError("wrong answer checksum")
    digit = r[1]
    margin = int.from_bytes(r[2:5], "little")
    scores = [int.from_bytes(r[5 + 3 * c:8 + 3 * c], "little", signed=True) for c in range(10)]
    return digit, margin, scores


def main():
    port = sys.argv[1] if len(sys.argv) > 1 else "COM8"
    lines = (HERE / "vectors.txt").read_text().split("\n")
    lines = [l for l in lines if l.strip()]
    if len(sys.argv) > 2:
        lines = lines[: int(sys.argv[2])]

    with serial.Serial(port, 921_600, timeout=1) as p:
        p.write(b"\xC0")                      # the FPGA ignores the XIAO during the test
        time.sleep(0.1)
        p.reset_input_buffer()

        # Special frames
        p.write(b"\xA6")
        print("A6 (no digit)          ->", p.read(1).hex() or "nothing", "(expected 5b)")
        bad = bytearray(frame([1] * 196))
        bad[-1] ^= 0xFF
        p.write(bad)
        print("wrong checksum         ->", p.read(1).hex() or "nothing", "(expected ee)")
        p.write(frame([1] * 196)[:40])
        print("truncated frame        ->", p.read(1).hex() or "nothing", "(expected ee)")

        different = 0
        t0 = time.time()
        for n, line in enumerate(lines):
            v = list(map(int, line.split()))
            x, scores_py, digit_py, margin_py = v[:196], v[196:206], v[206], v[207]
            p.write(frame(x))
            digit, margin, scores = read_answer(p)
            if (digit, margin, scores) != (digit_py, margin_py, scores_py):
                different += 1
                if different <= 5:
                    print(f"image {n}: FPGA {digit} {margin} {scores}; Python {digit_py} {margin_py} {scores_py}")
            if (n + 1) % 1000 == 0:
                print(f"  {n + 1} images, {different} different")
        dt = time.time() - t0
        p.write(b"\xC1")                      # listen to the XIAO again

    print(f"{len(lines)} images: {different} different from Python "
          f"({1000 * dt / len(lines):.1f} ms per image, almost all UART)")
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()

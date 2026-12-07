"""
Stage 5: tests the XIAO camera wired straight to the FPGA.

The XIAO (arduino/direct_camera) sends every raw 116 x 116 image to the FPGA
(B6 frame on the XIAO port, 2,000,000 baud) and the FPGA answers 5D on the PC
port.

Test (default): stops the XIAO's continuous sending and asks it for n images
with the 'f' command; the XIAO sends each one to the FPGA and also to the PC.
The FPGA's 5D answer is compared byte by byte with the one Python computes for
that same image (test_stage4.expected_answer), passing the threshold of each
frame on to the next one as the FPGA does. At the end the XIAO goes back to
continuous sending.

--live: only listens to the FPGA while the XIAO sends and prints what it sees.

Usage (from the repository root):
    python fpga/recognizer/test_camera.py [COM8] [COM9] [number of images]
    python fpga/recognizer/test_camera.py --live [COM8] [seconds]
"""
import io
import sys
import time
from pathlib import Path

import numpy as np
import serial

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_stage4 import BAUD, FIELDS, LEN, ROOT, expected_answer, read_answer  # noqa: E402

SIDE = 116


def open_xiao(port):
    """Opens the XIAO's USB without touching DTR or RTS (which would reset it),
    with a large buffer: if the PC stops reading for 100 ms, the XIAO drops the rest."""
    x = serial.Serial()
    x.port, x.baudrate, x.timeout = port, 115200, 4
    x.dtr = x.rts = False
    x.open()
    if hasattr(x, "set_buffer_size"):
        x.set_buffer_size(rx_size=1 << 20)
    return x


def send_and_wait(x, command, text, tries=5):
    for _ in range(tries):
        x.write(command)
        end = time.time() + 2
        while time.time() < end:
            if text in x.readline().decode("utf-8", "replace"):
                return
    raise RuntimeError(f"the XIAO did not answer {command!r}")


def read_image(x, wanted):
    """(number, image) of requested image number 'wanted' (the first one to
    arrive if None), as the XIAO sends it over USB: 'IMG 116 116 sum number',
    the rows in hexadecimal and 'END'. The XIAO's USB sometimes stalls for a
    few seconds or loses pieces: images that arrive late are skipped and the
    image is None if it arrived damaged or did not arrive."""
    end = time.time() + 6
    while time.time() < end:
        block = x.read_until(b"END")
        if not block.endswith(b"END"):
            break
        lines = block.decode("utf-8", "replace").splitlines()
        head = [i for i, l in enumerate(lines) if l.startswith(f"IMG {SIDE} {SIDE} ")]
        parts = lines[head[-1]].split() if head else []
        if len(parts) != 5:
            return None, None
        total, number = int(parts[3]), int(parts[4])
        if wanted is not None and number < wanted:
            continue                                      # an earlier one that arrived late
        try:
            rows = [bytes.fromhex(l.strip()) for l in lines[head[-1] + 1:-1]]
        except ValueError:
            return number, None
        img = np.frombuffer(b"".join(rows), np.uint8)
        if img.size != SIDE * SIDE or int(img.sum(dtype=np.uint64)) != total:
            return number, None
        return number, img.reshape(SIDE, SIDE)
    return None, None


def field(d, c):
    return (d["digit"], d["margin"], d["scores"]) if c == "net" else d[c]


def same(a, b):
    return np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


def test(fpga_port, xiao_port, n):
    model = dict(np.load(ROOT / "model" / "model.npz", allow_pickle=False))
    failures = {c: 0 for c in FIELDS + ("t", "inputs", "net")}
    different, lost, digits, keep = 0, 0, [], []
    with serial.Serial(fpga_port, BAUD, timeout=3) as p, open_xiao(xiao_port) as x:
        p.write(b"\xC1")                                  # the FPGA listens to the XIAO
        send_and_wait(x, b"d", "stopped")
        time.sleep(0.1)
        p.reset_input_buffer()
        x.reset_input_buffer()
        state = base = None
        t0 = time.time()
        for k in range(n):
            x.write(b"f")
            r = p.read(LEN)                               # arrives within ~100 ms
            if len(r) != LEN or r[0] != 0x5D:
                raise RuntimeError(f"unexpected answer from the FPGA ({len(r)} bytes): {r[:24].hex()}")
            number, img = read_image(x, None if base is None else base + k)
            if img is not None and base is None:
                base = number - k
            if img is None or number != base + k:         # damaged on the USB, not in the FPGA:
                lost += 1                                 # the threshold is taken again from the FPGA
                state = None
                continue
            if state is None:                             # depends on what came before
                state = (r[1], bool(r[3] & 1))
            exp, state = expected_answer(img, *state, model)
            fpga, py = read_answer(io.BytesIO(r)), read_answer(io.BytesIO(exp))
            bad = [c for c in failures if not same(field(fpga, c), field(py, c))]
            for c in bad:
                failures[c] += 1
            if r != exp:
                different += 1
                keep.append(img)
            digits.append("-" if fpga["empty"] else str(fpga["digit"]))
            if (k + 1) % 10 == 0:
                print(f"  {k + 1} images, {different} different from Python; "
                      f"last digits: {' '.join(digits[-10:])}")
        dt = time.time() - t0
        send_and_wait(x, b"c", "continuous")

    if keep:
        (HERE / "sim").mkdir(exist_ok=True)
        np.save(HERE / "sim" / "camera_different.npy", np.array(keep))
        print("  different images saved to sim/camera_different.npy")
    print(f"{n} camera images ({1000 * dt / n:.0f} ms each, almost all the XIAO's USB): "
          f"{different} answers different from Python"
          + (f", {lost} images damaged on the USB (not compared)" if lost else ""))
    for c, v in failures.items():
        if v:
            print(f"  {c:10s} different: {v}")
    return 1 if different else 0


def live(fpga_port, seconds):
    """Listens to the 5D answers while the XIAO sends images nonstop."""
    n = errors = 0
    with serial.Serial(fpga_port, BAUD, timeout=1) as p:
        p.write(b"\xC1")
        p.reset_input_buffer()
        t0 = last = time.time()
        while time.time() - t0 < seconds:
            b = p.read(1)
            if not b:
                continue
            if b == b"\xEE":
                errors += 1
                continue
            if b != b"\x5D":
                continue
            r = b + p.read(LEN - 1)
            if len(r) != LEN or sum(r[1:-1]) & 0xFF != r[-1]:
                errors += 1
                continue
            n += 1
            if time.time() - last >= 0.5:
                d = read_answer(io.BytesIO(r))
                seen = "-" if d["empty"] else d["digit"]
                print(f"digit {seen}  margin {d['margin']:6d}  t {d['t_used']:3d}  "
                      f"ink {d['n_ink']:5d}  blobs {d['labels']:3d}")
                last = time.time()
    print(f"{n} answers in {seconds} s ({n / seconds:.1f} per second), {errors} with errors")
    return 1 if errors else 0


def main():
    args = sys.argv[1:]
    if args[:1] == ["--live"]:
        sys.exit(live(args[1] if len(args) > 1 else "COM8", float(args[2]) if len(args) > 2 else 10))
    sys.exit(test(args[0] if args else "COM8", args[1] if len(args) > 1 else "COM9",
                  int(args[2]) if len(args) > 2 else 50))


if __name__ == "__main__":
    main()

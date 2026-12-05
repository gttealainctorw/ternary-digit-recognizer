"""
Live viewer for the XIAO camera (arduino/digit_camera sketch).

Opens a window with what the camera sees (the central square being analyzed)
and the recognized digit, to help frame the sheet. It only uses the Python
standard library: tkinter for the window and the arduino-cli serial monitor to
talk to the board (close the IDE's serial monitor first).

Usage:
    python tools/camera_viewer.py --port COM9

Keys in the window:
    g   saves the current image to data/camera/saved/ (for tests and documents)
    h   horizontal mirror    v   vertical flip    q   quit

It also writes every reading to --log (default data/camera/viewer.log) and
the latest image to data/camera/latest.txt, in the same format as the
sketch's 'f' command.
"""
import argparse
import queue
import re
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAMERA = ROOT / "data" / "camera"
CLI_WINDOWS = r"C:\Program Files\Arduino IDE\resources\app\lib\backend\resources\arduino-cli.exe"
ZOOM = 4


def reader(process, q):
    """Splits the monitor output into images ('IMG w h' ... 'END') and readings ('SEEN ...')."""
    image, rows, width, height = None, [], 0, 0
    for raw in process.stdout:
        line = raw.decode("utf-8", "replace").strip()
        if image is not None:
            if line == "END" or len(rows) == height:
                if len(rows) == height and all(len(r) == 2 * width for r in rows):
                    q.put(("image", (width, height, rows)))
                image, rows = None, []
            else:
                rows.append(line)
            continue
        m = re.search(r"IMG (\d+) (\d+)", line)
        if m:
            image, rows = True, []
            width, height = int(m.group(1)), int(m.group(2))
            continue
        i = line.rfind("SEEN")
        if i >= 0:
            q.put(("reading", line[i:]))


class Viewer:
    def __init__(self, root, process, log):
        self.process, self.log = process, log
        self.queue = queue.Queue()
        self.latest = None
        self.latest_time = 0.0         # when the latest image arrived
        self.requested = 0.0           # when streaming mode was requested
        root.title("XIAO: what the camera sees")
        self.canvas = tk.Label(root, bg="black")
        self.canvas.pack()
        self.digit = tk.Label(root, text="-", font=("Consolas", 48, "bold"))
        self.digit.pack()
        self.detail = tk.Label(root, text="waiting for the board...", font=("Consolas", 10))
        self.detail.pack()
        tk.Label(root, text="g: save photo   h: mirror   v: flip   q: quit").pack()
        root.bind("<Key>", self.key)
        self.root = root
        threading.Thread(target=reader, args=(process, self.queue), daemon=True).start()
        self.tick()

    def send(self, text):
        try:
            self.process.stdin.write(text.encode())
            self.process.stdin.flush()
        except OSError:
            pass

    def key(self, event):
        if event.char == "q":
            self.root.destroy()
        elif event.char in "hv":
            self.send(event.char)
        elif event.char == "g" and self.latest:
            path = CAMERA / "saved" / time.strftime("photo_%Y%m%d_%H%M%S.txt")
            path.parent.mkdir(parents=True, exist_ok=True)
            self.save(path)
            self.detail.config(text=f"saved {path.name}")

    def save(self, path):
        width, height, rows = self.latest
        path.write_text(f"IMG {width} {height}\n" + "\n".join(rows) + "\nEND\n", encoding="utf-8")

    def tick(self):
        while not self.queue.empty():
            kind, data = self.queue.get()
            if kind == "image":
                self.latest = data
                self.latest_time = time.time()
                width, height, rows = data
                pgm = f"P5 {width} {height} 255\n".encode() + bytes.fromhex("".join(rows))
                self.photo = tk.PhotoImage(data=pgm, format="PPM").zoom(ZOOM)
                self.canvas.config(image=self.photo)
                self.save(CAMERA / "latest.txt")
            else:
                m = re.match(r"SEEN (\S)(.*)", data)
                if m:
                    self.digit.config(text=m.group(1), fg="green" if m.group(1) != "-" else "gray")
                    self.detail.config(text=m.group(2).strip())
                with open(self.log, "a", encoding="utf-8") as f:
                    f.write(time.strftime("%H:%M:%S ") + data + "\n")
        now = time.time()
        if now - self.latest_time > 2.0 and now - self.requested > 2.0:   # (re)enable streaming mode
            self.send("s")
            self.requested = now
        self.root.after(50, self.tick)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="COM9")
    p.add_argument("--cli", default=CLI_WINDOWS, help="path to arduino-cli")
    p.add_argument("--log", default=str(CAMERA / "viewer.log"))
    a = p.parse_args()
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen([a.cli, "monitor", "-p", a.port, "--config", "baudrate=115200", "--quiet"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    root = tk.Tk()
    Viewer(root, process, a.log)
    try:
        root.mainloop()
    finally:
        try:                                             # leave the board without streaming
            process.stdin.write(b"p")
            process.stdin.flush()
        except OSError:
            pass
        process.terminate()


if __name__ == "__main__":
    main()

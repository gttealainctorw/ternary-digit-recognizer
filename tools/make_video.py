"""
Renders the explainer video (1080 × 1920, 9:16) from the real model and real
camera frames. Usage, from the project root:

    python tools/make_video.py --lang en --out video_en.mp4
    python tools/make_video.py --lang es --out video_es.mp4
    python tools/make_video.py --lang es --still 13.0      # one frame as PNG, for checking

Nothing in the video is drawn by hand: the preprocessing stages are those of
python/preprocess.py, the connections that light up are the ternary weights of
model/model.npz, and the brightness of every neuron is its integer activation.

Needs NumPy, SciPy, Pillow and PyAV (pip install scipy pillow av).
"""
import argparse
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, zoom

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
import preprocess as pp                      # noqa: E402
from photos import read_capture              # noqa: E402
from ternary_net import H_MAX                # noqa: E402

W, H, FPS = 1080, 1920, 30
FONTS = Path("C:/Windows/Fonts")
POS = np.array([0.25, 0.70, 1.00], np.float32)       # weight +1 / positive contribution
NEG = np.array([1.00, 0.40, 0.10], np.float32)       # weight −1 / negative contribution
WARM = np.array([1.00, 0.85, 0.55], np.float32)      # active neuron
COOL = np.array([0.55, 0.75, 1.00], np.float32)      # resting neuron
INK = np.array([0.80, 0.93, 1.00], np.float32)       # input cells

MAIN = "9_far_blobs.txt"
QUICK = ["2.txt", "5_or_stroke.txt", "0.txt", "8_03.txt", "4_m256.txt", "3.txt", "7_03.txt"]

TEXT = {
    "es": {
        "hook1": "¿Cuánta IA cabe en 17 KB?",
        "hook2": "Una red neuronal que lee dígitos escritos a mano\nen una placa del tamaño de un pulgar",
        "stages": ["Lo que ve la cámara del XIAO ESP32-S3", "Se aplana la iluminación",
                   "Umbral de Otsu: tinta o papel", "Se quita lo que no es el dígito",
                   "14 × 14 = 196 entradas (de 0 a 4)"],
        "step": "Paso {} de 5",
        "l1": "Capa 1: pesos de solo −1, 0 y +1",
        "l1b": "no multiplica: suma y resta bits",
        "hid": "256 neuronas ocultas",
        "hidb": "cada una = 42 conteos de bits",
        "l2": "Capa 2: pesos enteros de 8 bits",
        "out": "Resultado: {}",
        "outb": "margen de confianza {}",
        "exact": "Todo con enteros",
        "exactb": "Python, C y el microcontrolador\ndan el mismo resultado, bit a bit",
        "quick": "Fotos reales de la cámara",
        "camera": "cámara",
        "stats": [("98.43 %", "de aciertos en MNIST"), ("17 448 bytes", "todo el modelo"),
                  ("≈ 25 ms", "por foto en un ESP32-S3"), ("0", "multiplicaciones en la capa 1"),
                  ("0 librerías", "de machine learning")],
        "next": "Siguiente paso: una FPGA",
        "nextb": "cámara → FPGA → display de 7 segmentos",
        "cycles": "256 ciclos de reloj por imagen",
    },
    "en": {
        "hook1": "How much AI fits in 17 KB?",
        "hook2": "A neural network that reads handwritten digits\non a board the size of a thumb",
        "stages": ["What the XIAO ESP32-S3 camera sees", "The lighting is flattened",
                   "Otsu threshold: ink or paper", "Everything that is not the digit is removed",
                   "14 × 14 = 196 inputs (0 to 4)"],
        "step": "Step {} of 5",
        "l1": "Layer 1: weights of only −1, 0 and +1",
        "l1b": "no multiplications: it adds and subtracts bits",
        "hid": "256 hidden neurons",
        "hidb": "each one = 42 bit counts",
        "l2": "Layer 2: 8-bit integer weights",
        "out": "Result: {}",
        "outb": "confidence margin {}",
        "exact": "Integers only",
        "exactb": "Python, C and the microcontroller\ngive the same result, bit for bit",
        "quick": "Real camera frames",
        "camera": "camera",
        "stats": [("98.43 %", "accuracy on MNIST"), ("17,448 bytes", "the whole model"),
                  ("≈ 25 ms", "per frame on an ESP32-S3"), ("0", "multiplications in layer 1"),
                  ("0 libraries", "for machine learning")],
        "next": "Next step: an FPGA",
        "nextb": "camera → FPGA → 7-segment display",
        "cycles": "256 clock cycles per image",
    },
}
AUTHOR = "Carlos Alain Martínez Aguilar"
REPO = "github.com/gttealainctorw/ternary-digit-recognizer"

# ---------------------------------------------------------------- timeline (s)
T_HOOK, T_PRE, T_MORPH, T_L1, T_HID, T_L2, T_OUT, T_EXACT = 0.0, 3.5, 10.0, 11.2, 13.8, 15.6, 17.4, 21.0
T_QUICK, QUICK_DT = 24.0, 1.4
T_STATS = T_QUICK + QUICK_DT * len(QUICK)
T_NEXT = T_STATS + 6.5
T_END = T_NEXT + 5.0
STAGE_DT = (T_MORPH - T_PRE) / 5


# ---------------------------------------------------------------- data
def analyze(model, name):
    img = read_capture((ROOT / "data" / "camera" / "dev" / name).read_text(encoding="utf-8"))
    flat = pp.flatten(pp.smooth(255 - img.astype(np.int32)))
    t = pp.otsu_threshold(np.bincount(flat.ravel(), minlength=256))
    x = pp.preprocess(img, light_ink=False)
    h = np.clip(x.ravel().astype(np.int32) @ model["T"].astype(np.int32) + model["B1"], 0, H_MAX)
    logits = h @ model["W2"].astype(np.int32) + model["B2"]
    s = np.sort(logits)
    stages = [img, (255 - flat).astype(np.uint8), np.where(flat > t, 0, 255).astype(np.uint8),
              np.where(pp.digit_ink(img, light_ink=False), 0, 255).astype(np.uint8)]
    return {"img": img, "stages": stages, "x": x.ravel().astype(np.float32), "h": h.astype(np.float32),
            "logits": logits, "pred": int(logits.argmax()), "margin": int(s[-1] - s[-2])}


def grid(n, step, y):
    r, c = np.divmod(np.arange(n * n), n)
    return np.stack([(c - (n - 1) / 2) * step, np.full(n * n, y), (r - (n - 1) / 2) * step], 1)


IN_POS = grid(14, 1.0, 12.0)
H_POS = grid(16, 0.95, 0.0)
OUT_POS = np.stack([(np.arange(10) - 4.5) * 1.5, np.full(10, -10.0), np.zeros(10)], 1)
CORNERS = np.array([[-0.44, 0, -0.44], [0.44, 0, -0.44], [0.44, 0, 0.44], [-0.44, 0, 0.44]])
G = {}


def setup(lang):
    model = dict(np.load(ROOT / "model" / "model.npz", allow_pickle=False))
    G["model"] = model
    G["T"] = model["T"].astype(np.float32)
    G["W2"] = model["W2"].astype(np.float32)
    G["main"] = analyze(model, MAIN)
    G["quick"] = [analyze(model, n) for n in QUICK]
    G["txt"] = TEXT[lang]
    G["font"] = {}
    rng = np.random.default_rng(3)
    G["bg_stars"] = rng.uniform([0, 0], [W, H], (260, 2))


def font(name, size):
    key = (name, size)
    if key not in G["font"]:
        G["font"][key] = ImageFont.truetype(str(FONTS / name), size)
    return G["font"][key]


# ---------------------------------------------------------------- camera
class Camera:
    def __init__(self, t):
        az = 0.42 * math.sin(2 * math.pi * t / 26.0) + 0.05
        el = math.radians(27 + 3 * math.sin(2 * math.pi * t / 17.0))
        dist, target = 50.0, np.array([0.0, 0.6, 0.0])
        self.pos = target + dist * np.array([math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)])
        f = target - self.pos
        self.f = f / np.linalg.norm(f)
        r = np.cross(self.f, [0.0, 1.0, 0.0])
        self.r = r / np.linalg.norm(r)
        self.u = np.cross(self.r, self.f)
        self.focal, self.cx, self.cy = 2500.0, W / 2, 1200.0

    def project(self, P):
        d = P - self.pos
        z = d @ self.f
        s = self.focal / z
        return np.stack([self.cx + (d @ self.r) * s, self.cy - (d @ self.u) * s], -1), s


# ---------------------------------------------------------------- drawing
def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def ramp(t, t0, dt):
    return ease((t - t0) / dt)


def splat(buf, pts, w, color):
    ix = np.rint(pts[:, 0]).astype(np.int64)
    iy = np.rint(pts[:, 1]).astype(np.int64)
    ok = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
    acc = np.bincount(iy[ok] * W + ix[ok], weights=w[ok], minlength=W * H).reshape(H, W)
    buf += acc[:, :, None].astype(np.float32) * color


def lines(buf, a, b, weight, color, progress=1.0, head=0.0):
    """Additive lines from a to b, drawn up to 'progress' (0..1) with a bright head."""
    if len(a) == 0 or progress <= 0:
        return
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    cnt = np.maximum(2, (length * progress * 0.7).astype(np.int64))
    idx = np.repeat(np.arange(len(a)), cnt)
    k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    u = k / (cnt[idx] - 1) * progress
    pts = a[idx] + d[idx] * u[:, None]
    w = weight[idx] / 0.7
    if head > 0 and progress < 1:
        w = w * (1 + head * np.exp(-((progress - u) / 0.05) ** 2))
    splat(buf, pts, w, color)


def dots(buf, xy, scale, radius, level, color):
    for (x, y), s, r, v in zip(xy, scale, radius, level):
        if v <= 0.002:
            continue
        sig = max(0.8, r * s)
        R = int(3 * sig) + 1
        x0, y0 = int(round(x)), int(round(y))
        if x0 < -R or x0 >= W + R or y0 < -R or y0 >= H + R:
            continue
        yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        k = np.exp(-(((xx + x0 - x) ** 2 + (yy + y0 - y) ** 2) / (2 * sig * sig))) * v
        ya, yb, xa, xb = max(0, y0 - R), min(H, y0 + R + 1), max(0, x0 - R), min(W, x0 + R + 1)
        buf[ya:yb, xa:xb] += k[ya - (y0 - R):yb - (y0 - R), xa - (x0 - R):xb - (x0 - R), None] * color


def quads(buf, corners, level, color):
    """corners: (n, 4, 2) on screen; level: (n,) brightness."""
    img = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(img)
    for c, v in zip(corners, level):
        if v > 0.003:
            dr.polygon([tuple(p) for p in c], fill=int(min(255, v * 255)))
    buf += np.asarray(img, np.float32)[:, :, None] / 255 * color


def input_corners_3d(cam):
    P = IN_POS[:, None, :] + CORNERS[None]
    xy, _ = cam.project(P.reshape(-1, 3))
    return xy.reshape(196, 4, 2)


def input_corners_2d():
    side, cx, cy = 820.0, W / 2, 1020.0
    r, c = np.divmod(np.arange(196), 14)
    cell = side / 14
    x0 = cx - side / 2 + c * cell
    y0 = cy - side / 2 + r * cell
    g = cell * 0.06
    return np.stack([np.stack([x0 + g, y0 + g], 1), np.stack([x0 + cell - g, y0 + g], 1),
                     np.stack([x0 + cell - g, y0 + cell - g], 1), np.stack([x0 + g, y0 + cell - g], 1)], 1)


def network(buf, cam, D, s):
    """s: dict with p1, l1, hid, p2, l2, out, dim, morph, xmix (previous digit for cross-fades)."""
    dim = s.get("dim", 1.0)
    x = D["x"] if s.get("xprev") is None else s["xprev"] * (1 - s["xmix"]) + D["x"] * s["xmix"]
    # input cells
    c3 = input_corners_3d(cam)
    m = s.get("morph", 1.0)
    corners = c3 if m >= 1 else input_corners_2d() * (1 - ease(m)) + c3 * ease(m)
    quads(buf, corners, (0.07 + 0.93 * x / 4) * dim * s.get("inp", 1.0), INK)
    in_xy, in_s = cam.project(IN_POS)
    h_xy, h_s = cam.project(H_POS)
    o_xy, o_s = cam.project(OUT_POS)
    # layer 1 connections: active input × non-zero ternary weight
    if s.get("p1", 0) > 0:
        act = np.flatnonzero(x > 0.05)
        T = G["T"][act]
        for sign, color in ((1, POS), (-1, NEG)):
            i, j = np.nonzero(T == sign)
            w = 0.055 * x[act][i] / 4 * s["l1"] * dim
            lines(buf, in_xy[act][i], h_xy[j], w, color, s["p1"], head=2.5)
    # hidden neurons
    h = D["h"] / max(1.0, D["h"].max())
    dots(buf, h_xy, h_s, np.full(256, 0.11), np.full(256, 0.10 * dim), COOL)
    dots(buf, h_xy, h_s, np.full(256, 0.16), 1.6 * h * s.get("hid", 0) * dim, WARM)
    # layer 2 connections: contribution h_j · W2[j, k]
    if s.get("p2", 0) > 0:
        contrib = D["h"][:, None] * G["W2"]
        cmax = np.abs(contrib).max()
        for sign, color in ((1, POS), (-1, NEG)):
            j, k = np.nonzero(contrib * sign > 0.03 * cmax)
            w = 0.55 * np.abs(contrib[j, k]) / cmax * s["l2"] * dim
            lines(buf, h_xy[j], o_xy[k], w, color, s["p2"], head=2.0)
    # output neurons
    z = (D["logits"] - D["logits"].max()) / 700.0
    p = np.exp(z) / np.exp(z).sum()
    out = s.get("out", 0)
    G["out_level"] = out * dim
    dots(buf, o_xy, o_s, np.full(10, 0.20), np.full(10, 0.18 * dim), COOL)
    dots(buf, o_xy, o_s, np.full(10, 0.34), 3.0 * p * out * dim, WARM)
    return o_xy


def finish(buf, t):
    """Glow, background, tone mapping. Returns a PIL RGB image."""
    small = buf.reshape(H // 4, 4, W // 4, 4, 3).mean((1, 3))
    glow = gaussian_filter(small, (5, 5, 0))
    glow = zoom(glow, (4, 4, 1), order=1)
    img = gaussian_filter(buf, (0.6, 0.6, 0)) + 1.1 * glow
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    bg = np.array([0.012, 0.016, 0.035], np.float32) + yy * np.array([0.010, 0.014, 0.040], np.float32)
    img = 1 - np.exp(-(img + bg))
    return Image.fromarray((np.clip(img, 0, 1) ** (1 / 1.15) * 255).astype(np.uint8))


# ---------------------------------------------------------------- text
def text(over, xy, s, size, alpha, bold=True, color=(255, 255, 255), anchor="mm", spacing=10):
    if alpha <= 0.01:
        return
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    d = ImageDraw.Draw(over)
    f = font(name, size)
    while size > 20 and d.multiline_textbbox((0, 0), s, font=f, spacing=spacing)[2] > W - 90:
        size -= 2                                                   # shrink until it fits the width
        f = font(name, size)
    a = int(255 * min(1.0, alpha))
    d.multiline_text((xy[0] + 3, xy[1] + 4), s, font=f, fill=(0, 0, 0, a // 2), anchor=anchor, align="center", spacing=spacing)
    d.multiline_text(xy, s, font=f, fill=color + (a,), anchor=anchor, align="center", spacing=spacing)


def caption(over, t, t0, t1, title, sub=None, y=250):
    a = min(ramp(t, t0, 0.35), 1 - ramp(t, t1 - 0.35, 0.35))
    rise = (1 - ramp(t, t0, 0.35)) * 25
    text(over, (W / 2, y + rise), title, 66, a)
    if sub:
        text(over, (W / 2, y + 95 + rise), sub, 44, a * 0.9, bold=False, color=(200, 215, 235))


def seven_segment(over, digit, cx, cy, size, alpha):
    on = {0: "abcdef", 1: "bc", 2: "abdeg", 3: "abcdg", 4: "bcfg", 5: "acdfg",
          6: "acdefg", 7: "abc", 8: "abcdefg", 9: "abcdfg"}[digit]
    L, T = size, size * 0.16
    seg = {"a": (0, -L, True), "g": (0, 0, True), "d": (0, L, True),
           "f": (-L / 2, -L / 2, False), "b": (L / 2, -L / 2, False),
           "e": (-L / 2, L / 2, False), "c": (L / 2, L / 2, False)}
    d = ImageDraw.Draw(over)
    for name, (dx, dy, horiz) in seg.items():
        x, y = cx + dx, cy + dy
        h2, t2 = L / 2 - T * 0.6, T / 2
        if horiz:
            pts = [(x - h2, y), (x - h2 + t2, y - t2), (x + h2 - t2, y - t2), (x + h2, y), (x + h2 - t2, y + t2), (x - h2 + t2, y + t2)]
        else:
            pts = [(x, y - h2), (x + t2, y - h2 + t2), (x + t2, y + h2 - t2), (x, y + h2), (x - t2, y + h2 - t2), (x - t2, y - h2 + t2)]
        col = (255, 60, 40) if name in on else (60, 20, 18)
        d.polygon(pts, fill=col + (int(255 * alpha),))


# ---------------------------------------------------------------- frame
def frame(i):
    t = i / FPS
    X = G["txt"]
    buf = np.zeros((H, W, 3), np.float32)
    cam = Camera(t)
    D = G["main"]
    labels = None
    photos = []                                                     # camera images, pasted without glow
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    if t < T_PRE:                                                   # hook
        a = 1 - ramp(t, T_PRE - 0.5, 0.5)
        network(buf, cam, D, {"p1": 1, "l1": 0.55, "hid": 0.8, "p2": 1, "l2": 0.6, "out": 0.7, "dim": a})
        text(over, (W / 2, 250 + 20 * (1 - ramp(t, 0.1, 0.4))), X["hook1"], 76, ramp(t, 0.1, 0.4) * a)
        text(over, (W / 2, 390), X["hook2"], 42, ramp(t, 0.6, 0.4) * a, bold=False, color=(200, 215, 235))
    elif t < T_MORPH:                                               # preprocessing in 2D
        k = min(4, int((t - T_PRE) / STAGE_DT))
        tk = t - T_PRE - k * STAGE_DT
        if k < 4:
            img = D["stages"][k]
            prev = D["stages"][k - 1] if k > 0 else None
            mix = ramp(tk, 0, 0.35) if prev is not None else 1.0
            a = ramp(t, T_PRE, 0.35)
            for im, w in ((prev, 1 - mix), (img, mix)):
                if im is not None and w > 0:
                    photos.append((im, w * a))
        else:
            mix = ramp(tk, 0, 0.35)
            photos.append((D["stages"][3], 1 - mix))
            quads(buf, input_corners_2d(), (0.07 + 0.93 * D["x"] / 4) * mix, INK)
        a = min(ramp(tk, 0.05, 0.3), 1 - ramp(tk, STAGE_DT - 0.25, 0.25)) if k < 4 else ramp(tk, 0.05, 0.3)
        text(over, (W / 2, 330), X["stages"][k], 54, a)
        text(over, (W / 2, 420), X["step"].format(k + 1), 36, a * 0.8, bold=False, color=(160, 180, 210))
    elif t < T_QUICK:                                               # the main digit through the network
        s = {"morph": ramp(t, T_MORPH, 1.1),
             "p1": ramp(t, T_L1, 2.4), "l1": 1.0 - 0.45 * ramp(t, T_L1 + 2.6, 1.0),
             "hid": ramp(t, T_HID - 0.3, 0.6),
             "p2": ramp(t, T_L2, 1.6), "l2": 1.0 - 0.3 * ramp(t, T_L2 + 1.8, 1.0),
             "out": ramp(t, T_OUT - 0.2, 0.5)}
        labels = network(buf, cam, D, s)
        caption(over, t, T_MORPH, T_L1, X["stages"][4])
        caption(over, t, T_L1, T_HID, X["l1"], X["l1b"])
        caption(over, t, T_HID, T_L2, X["hid"], X["hidb"])
        caption(over, t, T_L2, T_OUT, X["l2"])
        caption(over, t, T_OUT, T_EXACT, X["out"].format(D["pred"]), X["outb"].format(D["margin"]))
        caption(over, t, T_EXACT, T_QUICK + 0.2, X["exact"], X["exactb"])
    elif t < T_STATS + 0.6:                                         # quick sequence of real frames
        q = min(len(QUICK) - 1, int((t - T_QUICK) / QUICK_DT))
        tq = t - T_QUICK - q * QUICK_DT
        D = G["quick"][q]
        prev = (G["quick"][q - 1] if q > 0 else G["main"])["x"]
        s = {"xprev": prev, "xmix": ramp(tq, 0, 0.25),
             "p1": ramp(tq, 0.2, 0.55), "l1": 1.0, "hid": ramp(tq, 0.6, 0.2),
             "p2": ramp(tq, 0.75, 0.35), "l2": 1.0, "out": ramp(tq, 1.0, 0.2),
             "dim": 1 - ramp(t, T_STATS, 0.6)}
        labels = network(buf, cam, D, s)
        caption(over, t, T_QUICK, T_STATS, X["quick"], y=200)
        a = s["dim"]
        thumb = Image.fromarray(D["img"]).convert("RGB").resize((230, 230), Image.BILINEAR)
        over.paste(thumb, (60, 290))
        ImageDraw.Draw(over).rectangle((58, 288, 291, 521), outline=(120, 170, 255, int(255 * a)), width=3)
        text(over, (175, 550), X["camera"], 32, a, bold=False, color=(160, 190, 240))
        text(over, (900, 460), str(D["pred"]), 190, s["out"] * a, color=(255, 225, 160))
    else:                                                           # closing cards
        nd = G["quick"][-1]
        network(buf, cam, nd, {"p1": 1, "l1": 0.35, "hid": 0.5, "p2": 1, "l2": 0.4, "out": 0.5, "dim": 0.35})
        if t < T_NEXT:
            a = 1 - ramp(t, T_NEXT - 0.4, 0.4)
            for n, (big, small) in enumerate(X["stats"]):
                b = ramp(t, T_STATS + 0.3 + 0.55 * n, 0.4) * a
                y = 470 + n * 230
                text(over, (W / 2, y + 20 * (1 - b)), big, 96, b, color=(255, 225, 160))
                text(over, (W / 2, y + 80), small, 42, b, bold=False, color=(205, 220, 240))
        else:
            a = ramp(t, T_NEXT, 0.4)
            text(over, (W / 2, 380), X["next"], 70, a)
            text(over, (W / 2, 475), X["nextb"], 44, a, bold=False, color=(205, 220, 240))
            seq = [G["main"]["pred"]] + [d["pred"] for d in G["quick"]]
            shown = seq[int(max(0.0, t - T_NEXT - 0.6) / 0.6) % len(seq)]
            seven_segment(over, shown, W / 2, 900, 260, ramp(t, T_NEXT + 0.6, 0.4))
            text(over, (W / 2, 1270), X["cycles"], 40, ramp(t, T_NEXT + 1.0, 0.4), bold=False, color=(255, 150, 130))
            text(over, (W / 2, 1520), AUTHOR, 52, ramp(t, T_NEXT + 1.6, 0.4))
            text(over, (W / 2, 1600), REPO, 34, ramp(t, T_NEXT + 1.9, 0.4), bold=False, color=(150, 190, 255))

    img = finish(buf, t).convert("RGBA")
    for im, w in photos:                                            # stages are shown as they are
        box = (130, 610, 950, 1430)
        ph = Image.fromarray(im).resize((820, 820), Image.NEAREST).convert("RGBA")
        img.paste(Image.blend(img.crop(box), ph, min(1.0, w)), box)
    if labels is not None:                                          # digit labels under the outputs
        z = (D["logits"] - D["logits"].max()) / 700.0
        p = np.exp(z) / np.exp(z).sum()
        lab = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        for k, (x, y) in enumerate(labels):
            win = k == D["pred"] and G["out_level"] > 0.5
            text(lab, (x, y + 62), str(k), 46 if win else 38, 0.45 + 0.55 * p[k] * G["out_level"], bold=win,
                 color=(255, 225, 160) if win else (170, 190, 220))
        img = Image.alpha_composite(img, lab)
    return np.asarray(Image.alpha_composite(img, over).convert("RGB"))


def init(lang):
    setup(lang)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=sorted(TEXT))
    ap.add_argument("--out", default=None)
    ap.add_argument("--still", type=float, nargs="*", help="render these times (s) as PNG and exit")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.still:
        setup(a.lang)
        for t in a.still:
            Image.fromarray(frame(int(round(t * FPS)))).save(f"still_{a.lang}_{t:05.1f}.png")
        return
    import av
    n = int(T_END * FPS)
    out = a.out or f"video_{a.lang}.mp4"
    container = av.open(out, "w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=FPS)
    stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
    stream.options = {"crf": "19", "preset": "medium"}
    with Pool(a.workers, initializer=init, initargs=(a.lang,)) as pool:
        for i, arr in enumerate(pool.imap(frame, range(n), chunksize=4)):
            for packet in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(packet)
            if i % 150 == 0:
                print(f"{i}/{n} frames", flush=True)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print("written", out, f"({n / FPS:.1f} s)")


if __name__ == "__main__":
    main()

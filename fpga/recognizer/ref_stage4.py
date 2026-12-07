"""
Step-by-step model of normalize.vhd (stage 4): blob cleanup and steps 2 to 5
of the preprocessing, done the way the hardware does them.

Input: the 116 x 116 ink mask left by preprocess.vhd (f > t_used) and the
contrast flag that belongs to t_used. Output: the 196 network inputs (0..4)
and the intermediate values the FPGA returns in the 5D answer.

The hardware cannot walk each blob with a stack like C does, so:

1. Pass 1, by rows: each ink pixel takes the provisional label of a neighbor
   already seen (NW, N, NE, W) or a new one; if NE and W/NW carry different
   labels they are joined (union-find: the larger root points to the smaller).
   Each label accumulates size and box.
2. Resolution: from the last label to the first, each one adds its size and
   box to its parent's (the parent is always smaller), so the roots end up
   with the data of the whole blob. The root is the label of the blob's first
   pixel in reading order, which is the tie-break of C.
3. Root classification: roots touching two sides are deleted; the largest is
   the main blob; the others join if 3 d <= L or 8 size >= largest, repeating
   until nothing changes. Each label inherits "keep" from its parent.
4. Pass 2: the same provisional labels are regenerated, pixels that are not
   kept are erased from the mask, and row and column projections are counted
   for the box trimmed at 1 %.
5. OR reduction, moments, shear, centering and 2 x 2 count with integers.

Usage (from the repository root):  python fpga/recognizer/ref_stage4.py
compares the model with python/preprocess.py on the test images, each one
twice (as the FPGA will see them), and writes sim/vectors_stage4.txt.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "python"))
import preprocess as pp  # noqa: E402
from ref_preprocess import images, reference  # noqa: E402

SIDE = 116
MAX_LABEL = 383       # table entries 1..383; 384..511 are the line buffer
SIDE_D = 20           # pp.SIDE
FIELD = 28


def rdiv(a, b):
    """Like pp.rdiv: to the nearest, ties away from zero; b > 0."""
    return (a + b // 2) // b if a >= 0 else -((-a + b // 2) // b)


def label(nw, n, ne, w):
    """Provisional label of an ink pixel and the other one to join (0 = none).

    If N is ink, it is already joined to NW, NE and W; otherwise NW and W are
    already joined to each other and only NE has to be joined to whichever of
    the two is present."""
    if n:
        return n, 0
    if ne:
        return ne, (w or nw)
    return (w or nw), 0


def normalize(m, contrast):
    """m: 116 x 116 bool. Returns a dictionary with what the FPGA answers."""
    r = dict(empty=1, overflow=0, labels=0, total=0, y0=0, y1=0, x0=0, x1=0,
             nh=0, nw=0, N=0, cx=0, cy=0, inputs=np.zeros(196, np.uint8))
    if not contrast:
        return r
    H = W = SIDE
    mm = m.astype(bool).ravel().tolist()

    # ---------------------------------------------------------------- pass 1
    parent, size, cy0, cy1, cx0, cx1 = [0], [0], [0], [0], [0], [0]

    def root(a):
        while parent[a] != a:
            a = parent[a]
        return a

    line = [0] * W                  # labels of the previous row
    n_lab = 0
    for y in range(H):
        new = [0] * W
        for x in range(W):
            if not mm[y * W + x]:
                continue
            nw = line[x - 1] if y > 0 and x > 0 else 0
            n = line[x] if y > 0 else 0
            ne = line[x + 1] if y > 0 and x < W - 1 else 0
            w = new[x - 1] if x > 0 else 0
            e, other = label(nw, n, ne, w)
            if e == 0:
                if n_lab == MAX_LABEL:
                    r.update(overflow=1, labels=n_lab)
                    return r
                n_lab += 1
                e = n_lab
                parent.append(e); size.append(1)
                cy0.append(y); cy1.append(y); cx0.append(x); cx1.append(x)
            else:
                size[e] += 1
                cy0[e] = min(cy0[e], y); cy1[e] = max(cy1[e], y)
                cx0[e] = min(cx0[e], x); cx1[e] = max(cx1[e], x)
            if other:
                a, b = root(e), root(other)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            new[x] = e
        line = new
    r["labels"] = n_lab

    # ------------------------------------------------------------ resolution
    for l in range(n_lab, 0, -1):
        p = parent[l]
        assert p <= l
        if p != l:
            size[p] += size[l]
            cy0[p] = min(cy0[p], cy0[l]); cy1[p] = max(cy1[p], cy1[l])
            cx0[p] = min(cx0[p], cx0[l]); cx1[p] = max(cx1[p], cx1[l])

    # -------------------------------------------------------- classification
    PENDING, JOINED, DELETED = 0, 1, 2
    state = [PENDING] * (n_lab + 1)
    largest = main = 0
    for l in range(1, n_lab + 1):
        if parent[l] != l:
            continue
        sides = (cy0[l] == 0) + (cy1[l] == H - 1) + (cx0[l] == 0) + (cx1[l] == W - 1)
        if sides >= 2:
            state[l] = DELETED
        elif size[l] > largest:
            largest, main = size[l], l
    if main:
        state[main] = JOINED
        Y0, Y1, X0, X1 = cy0[main], cy1[main], cx0[main], cx1[main]
        changed = True
        while changed:
            changed = False
            for l in range(1, n_lab + 1):
                if parent[l] != l or state[l] != PENDING:
                    continue
                d = max(0, cy0[l] - Y1, Y0 - cy1[l], cx0[l] - X1, X0 - cx1[l])
                L = max(Y1 - Y0, X1 - X0) + 1
                if 3 * d <= L or 8 * size[l] >= largest:
                    state[l] = JOINED
                    Y0, Y1 = min(Y0, cy0[l]), max(Y1, cy1[l])
                    X0, X1 = min(X0, cx0[l]), max(X1, cx1[l])
                    changed = True
    keep = [False] * (n_lab + 1)
    total = 0
    for l in range(1, n_lab + 1):
        p = parent[l]
        if p == l:
            keep[l] = state[l] == JOINED
            if keep[l]:
                total += size[l]
        else:
            keep[l] = keep[p]
    r["total"] = total
    if total == 0:
        return r

    # ---------------------------------------------------------------- pass 2
    F = total // 100                # 100 acc > total  <=>  acc > F
    clean = [False] * (H * W)
    pcol = [0] * W
    acc = 0
    y0 = y1 = -1
    line = [0] * W
    n2 = 0
    for y in range(H):
        new = [0] * W
        prow = 0
        for x in range(W):
            if not mm[y * W + x]:
                continue
            nw = line[x - 1] if y > 0 and x > 0 else 0
            n = line[x] if y > 0 else 0
            ne = line[x + 1] if y > 0 and x < W - 1 else 0
            w = new[x - 1] if x > 0 else 0
            e, _ = label(nw, n, ne, w)
            if e == 0:
                n2 += 1
                e = n2
            new[x] = e
            if keep[e]:
                clean[y * W + x] = True
                prow += 1
                pcol[x] += 1
        line = new
        acc += prow
        if y0 < 0 and acc > F:
            y0 = y
        if y1 < 0 and acc >= total - F:
            y1 = y
    assert n2 == n_lab
    acc = 0
    x0 = x1 = -1
    for x in range(W):
        acc += pcol[x]
        if x0 < 0 and acc > F:
            x0 = x
        if x1 < 0 and acc >= total - F:
            x1 = x
    r.update(y0=y0, y1=y1, x0=x0, x1=x1)

    # -------------------------------------------------- OR reduction to 20
    h, w = y1 - y0 + 1, x1 - x0 + 1
    L = max(h, w)
    nh, nw = max(1, rdiv(h * SIDE_D, L)), max(1, rdiv(w * SIDE_D, L))
    Lq, Lr = divmod(L, SIDE_D)

    def cuts(n, side):
        """Start and end of each cell: [ya, yb) with ya = floor(k L / 20)."""
        q = rr = 0
        start = []
        for _ in range(n):
            start.append(q)
            q, rr = q + Lq, rr + Lr
            if rr >= SIDE_D:
                q, rr = q + 1, rr - SIDE_D
        end = start[1:] + [side]
        assert all(a < side for a in start) and all(b <= side for b in end)
        return [(a, max(b, a + 1)) for a, b in zip(start, end)]

    rows, cols = cuts(nh, h), cuts(nw, w)
    b = [[0] * nw for _ in range(nh)]
    N = Sx = Sy = Sxy = Syy = 0
    ny = [0] * nh
    for yy, (ya, yb) in enumerate(rows):
        for xx, (xa, xb) in enumerate(cols):
            v = any(clean[(y0 + i) * W + x0 + j] for i in range(ya, yb) for j in range(xa, xb))
            if v:
                b[yy][xx] = 1
                N += 1; ny[yy] += 1
                Sx += xx; Sy += yy; Sxy += xx * yy; Syy += yy * yy
    r.update(nh=nh, nw=nw, N=N)
    if N == 0:
        return r

    # ------------------------------------------------ shear and center of mass
    num, den = N * Sxy - Sx * Sy, N * Syy - Sy * Sy
    d = []
    for yy in range(nh):
        dy = rdiv(num * (N * yy - Sy), den * N) if den > 0 else 0
        d.append(max(-SIDE_D, min(SIDE_D, dy)))
    sx2 = Sx + SIDE_D * N - sum(ny[k] * d[k] for k in range(nh))
    cx, cy = rdiv(sx2, N), rdiv(Sy, N)
    r.update(cx=cx, cy=cy)

    # --------------------------------------------------- placement and count
    inputs = np.zeros(196, np.uint8)
    for yy in range(nh):
        for xx in range(nw):
            if b[yy][xx]:
                fy = yy + FIELD // 2 - cy
                fx = SIDE_D - d[yy] + xx + FIELD // 2 - cx
                if 0 <= fy < FIELD and 0 <= fx < FIELD:
                    inputs[(fy >> 1) * 14 + (fx >> 1)] += 1
    r["inputs"] = inputs
    r["empty"] = 0
    return r


def expected(m, contrast):
    """What python/preprocess.py gives starting from the same mask."""
    if not contrast:
        return np.zeros(196, np.uint8)
    clean = pp.remove_far(pp.remove_border(m.copy()))
    original = pp.digit_ink
    pp.digit_ink = lambda img, light_ink=True: clean
    try:
        return pp.preprocess(np.zeros((SIDE, SIDE), np.uint8)).ravel()
    finally:
        pp.digit_ink = original


def frames(items):
    """Each image twice, as in the board test: (name, time, img, ref, mask, contrast)."""
    t_prev, c_prev = 255, False          # what the FPGA holds after a reset
    for name, img in items:
        for k in range(2):
            ref = reference(img, t_prev)
            m = np.unpackbits(np.frombuffer(ref["mask"], np.uint8),
                              bitorder="little")[:SIDE * SIDE].reshape(SIDE, SIDE).astype(bool)
            yield name, k, img, ref, m, c_prev
            t_prev, c_prev = ref["t"], ref["contrast"]


def main():
    items = images()
    bad = 0
    empties = 0
    max_lab = 0
    candidates = []
    for k, (name, rep, img, ref, m, c) in enumerate(frames(items)):
        r = normalize(m, c)
        e = expected(m, c)
        if rep == 1:
            # On the second send the mask and the contrast are the frame's own:
            # it must give exactly preprocess.preprocess of the image.
            assert np.array_equal(e, pp.preprocess(img, light_ink=False).ravel()), name
        if not np.array_equal(r["inputs"], e) or r["overflow"]:
            bad += 1
            if bad <= 5:
                print("  different:", name, rep, r["overflow"], r["labels"])
        empties += r["empty"]
        max_lab = max(max_lab, r["labels"])
        candidates.append((m, c, r, name))
        if (k + 1) % 200 == 0:
            print(f"  {k + 1} frames")
    print(f"{2 * len(items)} frames: {bad} different from preprocess.py, {empties} empty, "
          f"at most {max_lab} labels ({MAX_LABEL} fit)")

    # Testbench vectors: extreme cases and a few normal ones.
    full = [t for t in candidates if not t[2]["empty"]]
    pick = [
        max(candidates, key=lambda t: t[2]["labels"]),                         # most labels
        next(t for t in candidates if not t[1]),                               # no contrast
        next((t for t in candidates if t[1] and t[2]["total"] == 0), None),    # nothing left
        min(full, key=lambda t: max(t[2]["y1"] - t[2]["y0"], t[2]["x1"] - t[2]["x0"])),  # smallest box
        max(full, key=lambda t: max(t[2]["y1"] - t[2]["y0"], t[2]["x1"] - t[2]["x0"])),  # largest box
        min(full, key=lambda t: t[2]["nw"]),                                   # narrowest
        min(full, key=lambda t: t[2]["nh"]),                                   # flattest
        max(full, key=lambda t: t[2]["cx"]),                                   # most slanted
        min(full, key=lambda t: t[2]["cx"]),
    ]
    pick += [t for t in candidates[::97] if not t[2]["empty"]][:5]
    vectors = [(m, c, r) for t in pick if t is not None for m, c, r, _ in [t]]
    print("cases:", [t[3] for t in pick if t is not None])
    (HERE / "sim").mkdir(exist_ok=True)
    with open(HERE / "sim" / "vectors_stage4.txt", "w") as f:
        for m, c, r in vectors:
            f.write("".join("1" if v else "0" for v in m.ravel()) + "\n")
            fields = [int(c), r["empty"], r["overflow"], r["labels"], r["total"], r["y0"], r["y1"],
                      r["x0"], r["x1"], r["nh"], r["nw"], r["N"], r["cx"], r["cy"]]
            f.write(" ".join(map(str, fields + list(r["inputs"]))) + "\n")
    print(f"sim/vectors_stage4.txt: {len(vectors)} masks")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

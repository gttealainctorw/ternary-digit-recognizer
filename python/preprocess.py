"""
Integer-only preprocessing of an image that contains one digit.

This is the exact reference for what `c/digits.c` does on the microcontroller:
both implementations must produce the same output, bit for bit.

Steps (each one is justified in docs/ALGORITHM.md):

1. Cleanup and threshold: a 3 × 3 mean against sensor noise, subtraction of
   the local mean to flatten the lighting, and Otsu's threshold, which splits
   ink from paper by maximizing the between-class variance. If the two classes
   are less than MIN_CONTRAST gray levels apart, the sheet is empty. Ink blobs
   that touch two sides of the image (sheet edge, table, shadows) and blobs
   that are small and far from the digit (notebook spiral, margin line, specks)
   are removed.
2. Bounding box of the ink ignoring the outer 1 % on each side (stray specks)
   and area-based OR reduction so that its longer side is 20 pixels, keeping
   the aspect ratio (the MNIST convention).
3. Shear deskew: the slant alpha = cov(x, y) / var(y) is estimated from
   second-order moments and each row is shifted by alpha·(y − ȳ).
4. Centering: the ink's center of mass is moved to the center of a 28 × 28 field.
5. 2 × 2 count reduction: 14 × 14 cells with values 0..4 (3 bits).
"""
import numpy as np

SIDE = 20          # longer side of the digit after rescaling
FIELD = 28         # MNIST field
OUT = FIELD // 2
BG_RADIUS = 6      # local-mean radius = longer image side / 6
TRIM = 10          # per mille of the ink ignored at each end of the box (1 %)
MIN_CONTRAST = 12  # minimum difference between mean ink and mean paper
FAR = 3            # a blob joins the digit if it is ≤ (longer side of its box) / FAR away; 0 = remove nothing
LARGE = 8          # ... or if it has at least 1/LARGE of the main blob's pixels


def rdiv(a, b):
    """Integer division rounding to nearest (ties away from zero); b > 0."""
    return (a + b // 2) // b if a >= 0 else -((-a + b // 2) // b)


def otsu_threshold(hist):
    """Threshold t that maximizes the between-class variance of {≤ t} and {> t}.

    With w0, w1 pixels and sums s0, s1 in each class, the between-class variance
    is proportional to (s0·w1 − s1·w0)² / (w0·w1) = (s0·N − S·w0)² / (w0·w1).
    The ratio is evaluated in double precision (IEEE 754), exactly as in C.
    """
    N = int(hist.sum())
    S = int(np.dot(np.arange(256), hist))
    w0 = s0 = 0
    best, t_best = -1.0, 0
    for t in range(256):
        w0 += int(hist[t])
        s0 += t * int(hist[t])
        w1 = N - w0
        if w0 == 0 or w1 == 0:
            continue
        num = float(s0 * N - S * w0)
        v = num * num / (float(w0) * float(w1))
        if v > best:
            best, t_best = v, t
    return t_best


def smooth(v):
    """3 × 3 mean (replicated borders), rounded down: reduces sensor noise."""
    h, w = v.shape
    p = np.pad(v.astype(np.int32), 1, mode="edge")
    return sum(p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)) // 9


def local_mean(v, r):
    """Mean (rounded down) of the (2r+1) × (2r+1) window clipped to the image border.

    Computed with the integral image; C uses a running sum per column, which
    yields exactly the same integer sums."""
    h, w = v.shape
    I = np.zeros((h + 1, w + 1), np.int64)
    I[1:, 1:] = v.astype(np.int64).cumsum(0).cumsum(1)
    y0, y1 = np.maximum(np.arange(h) - r, 0), np.minimum(np.arange(h) + r + 1, h)
    x0, x1 = np.maximum(np.arange(w) - r, 0), np.minimum(np.arange(w) + r + 1, w)
    S = I[y1][:, x1] - I[y0][:, x1] - I[y1][:, x0] + I[y0][:, x0]
    return S // ((y1 - y0)[:, None] * (x1 - x0)[None, :])


def flatten(v):
    """Subtracts the background (local mean of radius = longer side / 6) and centers on 128."""
    r = max(2, max(v.shape) // BG_RADIUS)
    return np.clip(v - local_mean(v, r) + 128, 0, 255)


def limits(projection, total):
    """First and last index of the projection, leaving out TRIM ‰ of the ink at each end."""
    acc = np.cumsum(projection)
    a = int(np.argmax(acc * 1000 > total * TRIM))
    b = int(np.argmax(acc * 1000 >= total * (1000 - TRIM)))
    return a, b


def has_contrast(hist, t):
    """Are Otsu's two classes at least MIN_CONTRAST gray levels apart?

    μ1 − μ0 ≥ C  ⟺  s1·w0 − s0·w1 ≥ C·w0·w1  (no divisions)."""
    v = np.arange(256)
    w0, w1 = int(hist[:t + 1].sum()), int(hist[t + 1:].sum())
    s0, s1 = int(np.dot(v[:t + 1], hist[:t + 1])), int(np.dot(v[t + 1:], hist[t + 1:]))
    return w0 > 0 and w1 > 0 and s1 * w0 - s0 * w1 >= MIN_CONTRAST * w0 * w1


def remove_border(ink):
    """Removes every ink blob (8-neighborhood) that touches two or more sides of the image.

    The sheet edge, the table or a shadow cross the image and touch two sides;
    a digit touches at most one, with a tip. Each blob that touches the border
    is traversed with an explicit stack, as in C; since blobs are disjoint, the
    result does not depend on the traversal order."""
    h, w = ink.shape
    border = np.zeros_like(ink)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    seeds = np.flatnonzero(ink & border)
    if len(seeds) == 0:
        return ink
    state = ink.astype(np.uint8).ravel()             # 0 paper, 1 unvisited ink, 2 visited
    for seed in seeds:
        if state[seed] != 1:
            continue
        state[seed] = 2
        blob, k, sides = [int(seed)], 0, 0
        while k < len(blob):
            y, x = divmod(blob[k], w)
            k += 1
            sides |= (y == 0) | (y == h - 1) << 1 | (x == 0) << 2 | (x == w - 1) << 3
            for yy in (y - 1, y, y + 1):
                if 0 <= yy < h:
                    for xx in (x - 1, x, x + 1):
                        if 0 <= xx < w and state[yy * w + xx] == 1:
                            state[yy * w + xx] = 2
                            blob.append(yy * w + xx)
        if bin(sides).count("1") >= 2:
            state[blob] = 0
    return (state > 0).reshape(h, w)


def components(ink):
    """Labels the ink blobs (8-neighborhood).

    Each ink pixel starts with its own number and repeatedly takes the largest
    one in its 3 × 3 neighborhood until nothing changes: in the end all pixels of
    a blob share a label. (C traverses each blob with a queue; the resulting
    blobs are the same.)
    Returns a list of (size, first pixel in reading order, y0, y1, x0, x1, indices)."""
    h, w = ink.shape
    label = np.where(ink, np.arange(1, h * w + 1).reshape(h, w), 0)
    while True:
        p = np.pad(label, 1)
        neighbors = np.max([p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3)], 0)
        new = np.where(ink, neighbors, 0)
        if np.array_equal(new, label):
            break
        label = new
    flat = label.ravel()
    indices = np.flatnonzero(flat)
    order = indices[np.argsort(flat[indices], kind="stable")]
    cuts = np.flatnonzero(np.diff(flat[order])) + 1
    blobs = []
    for group in np.split(order, cuts):
        ys, xs = group // w, group % w
        blobs.append((len(group), int(group.min()), int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max()), group))
    return blobs


def remove_far(ink):
    """Keeps the largest blob (the digit) and the blobs that can join it.

    With the digit's box [Y0, Y1] × [X0, X1], L its longer side and d the
    distance from a blob to that box (the larger of the row and column gaps, in
    pixels), the blob joins the digit if FAR·d ≤ L **or** if it has at least
    1/LARGE of the main blob's pixels. Joining grows the box, which may bring
    other blobs within reach; this repeats until nothing changes. Since the box
    only grows, the result does not depend on the order. Blobs that never join
    are removed.

    This removes the spiral holes, the margin line broken into pieces and the
    specks (small and far), and keeps the separate strokes of one digit (close)
    and the halves of a broken stroke (large). If two blobs tie in size, the
    main one is the first in reading order, as in C."""
    blobs = components(ink) if ink.any() else []
    if len(blobs) < 2:
        return ink
    main = min(range(len(blobs)), key=lambda k: (-blobs[k][0], blobs[k][1]))
    largest, _, Y0, Y1, X0, X1, _ = blobs[main]
    rest = [b for k, b in enumerate(blobs) if k != main]
    changed = True
    while changed:                      # a close blob grows the box and may bring others closer
        changed, far = False, []
        for b in rest:
            _, _, y0, y1, x0, x1, _ = b
            d = max(0, y0 - Y1, Y0 - y1, x0 - X1, X0 - x1)
            if FAR * d <= max(Y1 - Y0, X1 - X0) + 1 or LARGE * b[0] >= largest:
                Y0, Y1, X0, X1 = min(Y0, y0), max(Y1, y1), min(X0, x0), max(X1, x1)
                changed = True
            else:
                far.append(b)
        rest = far
    out = ink.copy().ravel()
    for b in rest:
        out[b[6]] = False
    return out.reshape(ink.shape)


def digit_ink(img, light_ink=True):
    """Step 1 of the preprocessing: the ink mask attributed to the digit.

    Smoothing, flat background, Otsu threshold, empty-sheet test (returns an
    empty mask) and removal of what crosses the image and of what is far away."""
    v = np.asarray(img, dtype=np.int32)
    if not light_ink:
        v = 255 - v
    f = flatten(smooth(v))
    hist = np.bincount(f.ravel(), minlength=256)
    t = otsu_threshold(hist)
    if not has_contrast(hist, t):
        return np.zeros(f.shape, bool)                    # empty sheet: only noise
    ink = remove_border(f > t)
    return remove_far(ink) if FAR else ink


def preprocess(img, light_ink=True, thin=False):
    """img: uint8 array of any size. Returns uint8 14 × 14 with values 0..4.

    light_ink=True for MNIST (white stroke on black); False for the camera (dark
    stroke on light paper), which is equivalent to inverting the image.

    thin=True is only for TRAINING: it reduces the stroke of the 20 × 20 digit
    to 1 pixel (skeleton), like a marker seen by the camera. The microcontroller
    never uses it.
    """
    # 1. Smoothing, flat background, Otsu threshold and cleanup.
    ink = digit_ink(img, light_ink)
    total = int(ink.sum())
    if total == 0:
        return np.zeros((OUT, OUT), np.uint8)            # empty sheet or all ink discarded

    # 2. Ink box without the outer TRIM ‰ on each side (ignores stray specks).
    y0, y1 = limits(ink.sum(1), total)
    x0, x1 = limits(ink.sum(0), total)
    box = ink[y0:y1 + 1, x0:x1 + 1]

    #    Area-based rescale to longer side = SIDE: target pixel d covers the
    #    sources [⌊d·L/SIDE⌋, ⌊(d+1)·L/SIDE⌋) and is ink if ANY of them is (a thin
    #    stroke does not break when reducing). If the cell is empty (enlarging),
    #    it takes source ⌊d·L/SIDE⌋; the last cell reaches the edge.
    h, w = box.shape
    L = max(h, w)
    nh, nw = max(1, rdiv(h * SIDE, L)), max(1, rdiv(w * SIDE, L))
    b = np.logical_or.reduceat(box, (np.arange(nh) * L) // SIDE, axis=0)
    b = np.logical_or.reduceat(b, (np.arange(nw) * L) // SIDE, axis=1)
    if thin:
        from augment import skeleton                      # only to generate training data
        b = skeleton(b)

    # 3. Integer moments and deskew: alpha = (N·Σxy − Σx·Σy) / (N·Σy² − (Σy)²).
    #    The shift of row y is round(alpha·(y − ȳ)) = round(num·(N·y − Σy) / (den·N)).
    ys, xs = np.nonzero(b)
    N = len(xs)
    if N == 0:
        return np.zeros((OUT, OUT), np.uint8)
    Sx, Sy = int(xs.sum()), int(ys.sum())
    Sxy, Syy = int((xs * ys).sum()), int((ys * ys).sum())
    num, den = N * Sxy - Sx * Sy, N * Syy - Sy * Sy
    width = nw + 2 * SIDE
    deskewed = np.zeros((nh, width), bool)
    for y in range(nh):
        d = rdiv(num * (N * y - Sy), den * N) if den > 0 else 0
        d = max(-SIDE, min(SIDE, d))
        deskewed[y, SIDE - d:SIDE - d + nw] = b[y]

    # 4. Center of mass to (FIELD/2, FIELD/2).
    ys, xs = np.nonzero(deskewed)
    N = len(xs)
    cy, cx = rdiv(int(ys.sum()), N), rdiv(int(xs.sum()), N)
    yy, xx = ys + (FIELD // 2 - cy), xs + (FIELD // 2 - cx)
    inside = (yy >= 0) & (yy < FIELD) & (xx >= 0) & (xx < FIELD)
    field = np.zeros((FIELD, FIELD), np.uint8)
    field[yy[inside], xx[inside]] = 1

    # 5. Count per 2 × 2 block.
    return field.reshape(OUT, 2, OUT, 2).sum((1, 3)).astype(np.uint8)

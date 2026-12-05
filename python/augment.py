"""
Data augmentation: variations the camera will produce and MNIST does not have.

Rotation and scale (affine transform with bilinear interpolation), stroke
thickness change (grayscale dilation or erosion with a 3 × 3 cross) and 1-pixel
stroke (skeleton), like a marker seen by the camera. Only used for training:
the microcontroller never needs it.
"""
import numpy as np


def rotate_scale(img, angle, scale):
    h, w = img.shape
    c = (h - 1) / 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) - c
    ca, sa = np.cos(angle) / scale, np.sin(angle) / scale
    sx, sy = ca * xx + sa * yy + c, -sa * xx + ca * yy + c          # inverse transform
    x0, y0 = np.floor(sx).astype(int), np.floor(sy).astype(int)
    fx, fy = sx - x0, sy - y0
    p = np.pad(img.astype(np.float32), 1)
    g = lambda a, b: p[np.clip(b + 1, 0, h + 1), np.clip(a + 1, 0, w + 1)]
    v = g(x0, y0) * (1 - fx) * (1 - fy) + g(x0 + 1, y0) * fx * (1 - fy) \
        + g(x0, y0 + 1) * (1 - fx) * fy + g(x0 + 1, y0 + 1) * fx * fy
    return np.clip(np.round(v), 0, 255).astype(np.uint8)


def change_thickness(img, k):
    """k = +1 thickens, −1 thins, 0 leaves the image unchanged."""
    if k == 0:
        return img
    p = np.pad(img, 1)
    neighbors = [p[1:-1, 1:-1], p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]
    return np.max(neighbors, 0) if k > 0 else np.min(neighbors, 0)


def skeleton(b):
    """Zhang–Suen (1984) thinning of a binary image: leaves a 1-pixel stroke.

    Imitates the stroke of a marker seen by the camera, which after reducing the
    digit to 20 × 20 is about 1 pixel wide (in MNIST it is 2 to 3). With P2..P9
    the 8 neighbors (N, NE, E, SE, S, SW, W, NW), B the number of ink neighbors
    and A the number of 0 → 1 transitions around the circle, a contour pixel is
    removed if 2 ≤ B ≤ 6, A = 1 and it is not an end point that would break the
    stroke.
    """
    b = np.asarray(b, bool).copy()
    while True:
        changed = False
        for step in (0, 1):
            p = np.pad(b, 1).astype(np.int32)
            P = [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]
            B = sum(P)
            A = sum((P[k] == 0) & (P[(k + 1) % 8] == 1) for k in range(8))
            if step == 0:
                c = (P[0] * P[2] * P[4] == 0) & (P[2] * P[4] * P[6] == 0)
            else:
                c = (P[0] * P[2] * P[6] == 0) & (P[0] * P[4] * P[6] == 0)
            remove = b & (B >= 2) & (B <= 6) & (A == 1) & c
            if remove.any():
                b &= ~remove
                changed = True
        if not changed:
            return b


def perturb(img, rng):
    """Rotation of ±12°, scale 0.85–1.15 and thickness −1/0/+1 (0 with probability 1/2)."""
    img = rotate_scale(img, rng.uniform(-0.21, 0.21), rng.uniform(0.85, 1.15))
    return change_thickness(img, rng.choice([-1, 0, 0, 1]))

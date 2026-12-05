/*
 * Implementation of digits.h. It is the exact translation of python/preprocess.py
 * and of the inference in python/ternary_net.py: both must match bit for bit.
 */
#include "digits.h"
#include "digits_model.h"

#define SIDE   20
#define FIELD  28
#define PAD    SIDE
#define DESKEWED_WIDTH (SIDE + 2 * PAD)
#define BG_RADIUS 6     /* local-mean radius = longer side / 6 */
#define TRIM      10    /* per mille of the ink ignored at each end of the box */
#define DIG_FAR   3     /* a blob joins the digit if it is <= (longer side of its box) / DIG_FAR away */
#define DIG_LARGE 8     /* ... or if it has at least 1/DIG_LARGE of the main blob's pixels */
#ifndef DIG_MIN_CONTRAST
#define DIG_MIN_CONTRAST 12  /* minimum difference between mean ink and mean paper */
#endif

/* Integer division rounding to nearest (ties away from zero); b > 0. */
static int64_t rdiv(int64_t a, int64_t b)
{
    return a >= 0 ? (a + b / 2) / b : -((-a + b / 2) / b);
}

static uint8_t value(const uint8_t *image, int i, int light_ink)
{
    return light_ink ? image[i] : (uint8_t)(255 - image[i]);
}

/* Otsu's threshold: maximizes (s0·N − S·w0)² / (w0·w1). */
static int otsu_threshold(const uint32_t hist[256])
{
    int64_t N = 0, S = 0, w0 = 0, s0 = 0;
    double best = -1.0;
    int t, t_best = 0;
    for (t = 0; t < 256; t++) { N += hist[t]; S += (int64_t)t * hist[t]; }
    for (t = 0; t < 256; t++) {
        int64_t w1;
        double num, v;
        w0 += hist[t];
        s0 += (int64_t)t * hist[t];
        w1 = N - w0;
        if (w0 == 0 || w1 == 0) continue;
        num = (double)(s0 * N - S * w0);
        v = num * num / ((double)w0 * (double)w1);
        if (v > best) { best = v; t_best = t; }
    }
    return t_best;
}

/* Are Otsu's classes at least DIG_MIN_CONTRAST levels apart?
 * μ1 − μ0 ≥ C  ⟺  s1·w0 − s0·w1 ≥ C·w0·w1 (no divisions). */
static int has_contrast(const uint32_t hist[256], int t)
{
    int64_t w0 = 0, w1 = 0, s0 = 0, s1 = 0;
    int v;
    for (v = 0; v < 256; v++)
        if (v <= t) { w0 += hist[v]; s0 += (int64_t)v * hist[v]; }
        else        { w1 += hist[v]; s1 += (int64_t)v * hist[v]; }
    return w0 > 0 && w1 > 0 && s1 * w0 - s0 * w1 >= (int64_t)DIG_MIN_CONTRAST * w0 * w1;
}

/* 3 x 3 mean with replicated borders, rounded down. */
static void smooth(const uint8_t *image, int width, int height, int light_ink, uint8_t *s)
{
    int x, y, dx, dy;
    for (y = 0; y < height; y++)
        for (x = 0; x < width; x++) {
            int sum = 0;
            for (dy = -1; dy <= 1; dy++)
                for (dx = -1; dx <= 1; dx++) {
                    int yy = y + dy, xx = x + dx;
                    if (yy < 0) yy = 0;
                    if (yy >= height) yy = height - 1;
                    if (xx < 0) xx = 0;
                    if (xx >= width) xx = width - 1;
                    sum += value(image, yy * width + xx, light_ink);
                }
            s[y * width + x] = (uint8_t)(sum / 9);
        }
}

/* f = clamp(s − local mean + 128): the mean of the (2r+1)² window clipped to the
 * border is obtained with running sums per column (only one array of 'width'). */
static void flatten(const uint8_t *s, int width, int height, uint8_t *f)
{
    static int32_t column[DIG_MAX_WIDTH];
    int L = width > height ? width : height;
    int r = L / BG_RADIUS, x, y;
    if (r < 2) r = 2;
    for (x = 0; x < width; x++) column[x] = 0;
    for (y = 0; y <= r && y < height; y++)
        for (x = 0; x < width; x++) column[x] += s[y * width + x];
    for (y = 0; y < height; y++) {
        int y0 = y - r < 0 ? 0 : y - r, y1 = y + r + 1 > height ? height : y + r + 1;
        int32_t acc = 0;
        if (y > 0) {
            if (y + r < height)
                for (x = 0; x < width; x++) column[x] += s[(y + r) * width + x];
            if (y - r - 1 >= 0)
                for (x = 0; x < width; x++) column[x] -= s[(y - r - 1) * width + x];
        }
        for (x = 0; x <= r && x < width; x++) acc += column[x];
        for (x = 0; x < width; x++) {
            int x0 = x - r < 0 ? 0 : x - r, x1 = x + r + 1 > width ? width : x + r + 1;
            int32_t g;
            if (x > 0) {
                if (x + r < width) acc += column[x + r];
                if (x - r - 1 >= 0) acc -= column[x - r - 1];
            }
            g = s[y * width + x] - acc / ((y1 - y0) * (x1 - x0)) + 128;
            f[y * width + x] = (uint8_t)(g < 0 ? 0 : g > 255 ? 255 : g);
        }
    }
}

/* First and last index, leaving out TRIM per mille of the ink at each end. */
static void limits(const int32_t *projection, int n, int64_t total, int *a, int *b)
{
    int64_t acc = 0;
    int i;
    *a = -1;
    *b = n - 1;
    for (i = 0; i < n; i++) {
        acc += projection[i];
        if (*a < 0 && acc * 1000 > total * TRIM) *a = i;
        if (acc * 1000 >= total * (1000 - TRIM)) { *b = i; break; }
    }
}

static uint16_t queue[DIG_MAX_WIDTH * DIG_MAX_HEIGHT];

/* Traverses the blob (8-neighborhood) that contains `seed`: changes its pixels
 * from value `from` to value `to` and leaves their indices in `queue`. Returns
 * how many there are and their box in c = {y0, y1, x0, x1}. */
static int traverse(uint8_t *m, int width, int height, int seed, uint8_t from, uint8_t to, int c[4])
{
    int length = 0, read = 0;
    m[seed] = to;
    queue[length++] = (uint16_t)seed;
    c[0] = height; c[1] = -1; c[2] = width; c[3] = -1;
    while (read < length) {
        int p = queue[read++], y = p / width, x = p % width, dy, dx;
        if (y < c[0]) c[0] = y;
        if (y > c[1]) c[1] = y;
        if (x < c[2]) c[2] = x;
        if (x > c[3]) c[3] = x;
        for (dy = -1; dy <= 1; dy++)
            for (dx = -1; dx <= 1; dx++) {
                int yy = y + dy, xx = x + dx;
                if (yy >= 0 && yy < height && xx >= 0 && xx < width && m[yy * width + xx] == from) {
                    m[yy * width + xx] = to;
                    queue[length++] = (uint16_t)(yy * width + xx);
                }
            }
    }
    return length;
}

/* Removes every ink blob that touches two or more sides of the image: the sheet
 * edge, the table or a shadow cross the image; a digit touches at most one
 * side. A blob touches a side if its box reaches it.
 * Input m: 0 paper, 1 ink. Output: 0 paper, 1 or 2 ink. */
static void remove_border(uint8_t *m, int width, int height)
{
    int k, side, c[4];
    for (side = 0; side < 4; side++) {
        int n = (side < 2) ? width : height;
        for (k = 0; k < n; k++) {
            int seed = side == 0 ? k : side == 1 ? (height - 1) * width + k
                     : side == 2 ? k * width : k * width + width - 1;
            int length, j;
            if (m[seed] != 1) continue;
            length = traverse(m, width, height, seed, 1, 2, c);
            if ((c[0] == 0) + (c[1] == height - 1) + (c[2] == 0) + (c[3] == width - 1) >= 2)
                for (j = 0; j < length; j++) m[queue[j]] = 0;
        }
    }
}

/* Keeps the largest blob (the digit; on a tie, the first in reading order) and
 * the blobs that can join it. With L the longer side of the box and d the
 * distance from a blob to it (the larger of the row and column gaps), the blob
 * joins the digit if DIG_FAR·d ≤ L or if it has at least 1/DIG_LARGE of the main
 * blob's pixels; then the box grows and may bring others within reach, and this
 * repeats until nothing changes. Blobs that never join are removed: spiral
 * holes, the margin line broken into pieces and specks. Since the box only
 * grows, the result does not depend on the order.
 * Input: 0 paper, any other value ink. Output: 0 paper, any other value ink. */
static void remove_far(uint8_t *m, int width, int height)
{
    int i, j, n = width * height, largest = 0, main_seed = 0, changed = 1, c[4], D[4];
    uint8_t v = 2, w = 3;                            /* 4 = part of the digit */
    for (i = 0; i < n; i++) m[i] = m[i] != 0;
    for (i = 0; i < n; i++)                          /* the largest blob */
        if (m[i] == 1) {
            int length = traverse(m, width, height, i, 1, 2, c);
            if (length > largest) { largest = length; main_seed = i; for (j = 0; j < 4; j++) D[j] = c[j]; }
        }
    if (largest == 0) return;
    traverse(m, width, height, main_seed, 2, 4, c);
    while (changed) {                                /* join close blobs while the box grows */
        uint8_t t;
        changed = 0;
        for (i = 0; i < n; i++)
            if (m[i] == v) {
                int length = traverse(m, width, height, i, v, w, c), d = 0;
                int L = (D[1] - D[0] > D[3] - D[2] ? D[1] - D[0] : D[3] - D[2]) + 1;
                if (c[0] - D[1] > d) d = c[0] - D[1];
                if (D[0] - c[1] > d) d = D[0] - c[1];
                if (c[2] - D[3] > d) d = c[2] - D[3];
                if (D[2] - c[3] > d) d = D[2] - c[3];
                if (DIG_FAR * d <= L || DIG_LARGE * length >= largest) {
                    if (c[0] < D[0]) D[0] = c[0];
                    if (c[1] > D[1]) D[1] = c[1];
                    if (c[2] < D[2]) D[2] = c[2];
                    if (c[3] > D[3]) D[3] = c[3];
                    for (j = 0; j < length; j++) m[queue[j]] = 4;
                    changed = 1;
                }
            }
        t = v; v = w; w = t;                         /* the blobs still far now hold the other value */
    }
    for (i = 0; i < n; i++)
        if (m[i] == v) m[i] = 0;
}

int digits_preprocess(const uint8_t *image, int width, int height, int light_ink,
                      uint8_t input[DIG_INPUTS])
{
    static uint8_t s[DIG_MAX_WIDTH * DIG_MAX_HEIGHT], f[DIG_MAX_WIDTH * DIG_MAX_HEIGHT];
    static uint32_t hist[256];
    static int32_t prow[DIG_MAX_HEIGHT], pcol[DIG_MAX_WIDTH];
    static uint8_t b[SIDE][SIDE];
    static uint8_t deskewed[SIDE][DESKEWED_WIDTH];
    static uint8_t field[FIELD][FIELD];
    int i, x, y, t, x0, x1, y0, y1, h, w, L, nh, nw;
    int64_t total, N, Sx, Sy, Sxy, Syy, num, den, cx, cy;

    for (i = 0; i < DIG_INPUTS; i++) input[i] = 0;
    if (width < 1 || height < 1 || width > DIG_MAX_WIDTH || height > DIG_MAX_HEIGHT) return -1;

    /* 1. Smoothing, flat background and Otsu threshold. */
    smooth(image, width, height, light_ink, s);
    flatten(s, width, height, f);
    for (i = 0; i < 256; i++) hist[i] = 0;
    for (i = 0; i < width * height; i++) hist[f[i]]++;
    t = otsu_threshold(hist);
    if (!has_contrast(hist, t)) return 0;            /* empty sheet: only noise */

    /* Ink mask (in s, no longer needed) without the blobs that cross the image
     * or that are far from the digit. */
    for (i = 0; i < width * height; i++) s[i] = f[i] > t;
    remove_border(s, width, height);
    remove_far(s, width, height);

    /* 2. Ink projections, box without the outer 1 % and rescale to longer side = SIDE. */
    for (y = 0; y < height; y++) prow[y] = 0;
    for (x = 0; x < width; x++) pcol[x] = 0;
    total = 0;
    for (y = 0; y < height; y++)
        for (x = 0; x < width; x++)
            if (s[y * width + x]) { prow[y]++; pcol[x]++; total++; }
    if (total == 0) return 0;
    limits(prow, height, total, &y0, &y1);
    limits(pcol, width, total, &x0, &x1);
    h = y1 - y0 + 1;
    w = x1 - x0 + 1;
    L = h > w ? h : w;
    nh = (int)rdiv((int64_t)h * SIDE, L); if (nh < 1) nh = 1;
    nw = (int)rdiv((int64_t)w * SIDE, L); if (nw < 1) nw = 1;
    /* Area reduction: target d covers [⌊d·L/SIDE⌋, ⌊(d+1)·L/SIDE⌋) and is ink if
     * any of those sources is; if the cell is empty (enlarging) it takes its
     * first source, and the last cell reaches the edge of the box. */
    for (y = 0; y < nh; y++) {
        int ya = (int)(((int64_t)y * L) / SIDE), yb = (int)(((int64_t)(y + 1) * L) / SIDE);
        if (y == nh - 1 || yb > h) yb = h;
        if (yb <= ya) yb = ya + 1;
        for (x = 0; x < nw; x++) {
            int xa = (int)(((int64_t)x * L) / SIDE), xb = (int)(((int64_t)(x + 1) * L) / SIDE);
            int yy, xx, any = 0;
            if (x == nw - 1 || xb > w) xb = w;
            if (xb <= xa) xb = xa + 1;
            for (yy = ya; yy < yb && !any; yy++)
                for (xx = xa; xx < xb; xx++)
                    if (s[(y0 + yy) * width + (x0 + xx)]) { any = 1; break; }
            b[y][x] = (uint8_t)any;
        }
    }

    /* 3. Integer moments and shear deskew. */
    N = Sx = Sy = Sxy = Syy = 0;
    for (y = 0; y < nh; y++)
        for (x = 0; x < nw; x++)
            if (b[y][x]) { N++; Sx += x; Sy += y; Sxy += (int64_t)x * y; Syy += (int64_t)y * y; }
    if (N == 0) return 0;
    num = N * Sxy - Sx * Sy;
    den = N * Syy - Sy * Sy;
    for (y = 0; y < nh; y++) {
        int64_t d = den > 0 ? rdiv(num * (N * y - Sy), den * N) : 0;
        if (d > PAD) d = PAD;
        if (d < -PAD) d = -PAD;
        for (x = 0; x < DESKEWED_WIDTH; x++) deskewed[y][x] = 0;
        for (x = 0; x < nw; x++) deskewed[y][PAD - d + x] = b[y][x];
    }

    /* 4. Center of mass to the center of the 28 x 28 field. */
    cx = cy = 0;
    for (y = 0; y < nh; y++)
        for (x = 0; x < DESKEWED_WIDTH; x++)
            if (deskewed[y][x]) { cx += x; cy += y; }
    cx = rdiv(cx, N);
    cy = rdiv(cy, N);
    for (y = 0; y < FIELD; y++)
        for (x = 0; x < FIELD; x++) field[y][x] = 0;
    for (y = 0; y < nh; y++)
        for (x = 0; x < DESKEWED_WIDTH; x++)
            if (deskewed[y][x]) {
                int64_t yy = y + (FIELD / 2 - cy), xx = x + (FIELD / 2 - cx);
                if (yy >= 0 && yy < FIELD && xx >= 0 && xx < FIELD) field[yy][xx] = 1;
            }

    /* 5. Count per 2 x 2 block: values 0..4. */
    for (y = 0; y < FIELD / 2; y++)
        for (x = 0; x < FIELD / 2; x++)
            input[y * (FIELD / 2) + x] = (uint8_t)(field[2 * y][2 * x] + field[2 * y][2 * x + 1] +
                                                   field[2 * y + 1][2 * x] + field[2 * y + 1][2 * x + 1]);
    return (int)N;
}

/* Number of set bits in a 32-bit word (parallel sum, no tables). */
static int popcount32(uint32_t v)
{
    v = v - ((v >> 1) & 0x55555555u);
    v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u);
    v = (v + (v >> 4)) & 0x0F0F0F0Fu;
    return (int)((v * 0x01010101u) >> 24);
}

int digits_classify(const uint8_t input[DIG_INPUTS], int32_t *margin)
{
    uint32_t planes[3][DIG_WORDS];
    int32_t logits[DIG_CLASSES];
    int i, j, k, p, best = 0, second;

    /* The input (0..4) is split into 3 bit planes: x = x0 + 2·x1 + 4·x2. */
    for (p = 0; p < 3; p++)
        for (k = 0; k < DIG_WORDS; k++) planes[p][k] = 0;
    for (i = 0; i < DIG_INPUTS; i++)
        for (p = 0; p < 3; p++)
            if ((input[i] >> p) & 1) planes[p][i >> 5] |= 1u << (i & 31);

    for (k = 0; k < DIG_CLASSES; k++) logits[k] = DIG_B2[k];

    /* Layer 1: z_j = Σ_p 2^p · (popcount(POS_j & x_p) − popcount(NEG_j & x_p)) + B1_j. */
    for (j = 0; j < DIG_HIDDEN; j++) {
        int32_t z = DIG_B1[j];
        for (p = 0; p < 3; p++) {
            int32_t s = 0;
            for (k = 0; k < DIG_WORDS; k++)
                s += popcount32(DIG_POS[j][k] & planes[p][k]) - popcount32(DIG_NEG[j][k] & planes[p][k]);
            z += s << p;
        }
        if (z < 0) z = 0;              /* ReLU */
        if (z > 255) z = 255;          /* 8-bit saturation */
        if (z)                         /* Layer 2: weighted sum with 8-bit weights */
            for (k = 0; k < DIG_CLASSES; k++) logits[k] += z * DIG_W2[j][k];
    }

    for (k = 1; k < DIG_CLASSES; k++)
        if (logits[k] > logits[best]) best = k;
    second = best == 0 ? 1 : 0;
    for (k = 0; k < DIG_CLASSES; k++)
        if (k != best && logits[k] > logits[second]) second = k;
    if (margin) *margin = logits[best] - logits[second];
    return best;
}

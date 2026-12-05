# Mathematical basis of the digit recognizer

This document justifies every step of the algorithm and explains why
everything can be computed with small integers. The reference implementation is
in `python/` (Python + NumPy, no machine-learning libraries) and the
microcontroller implementation is in `c/digits.c` (C99, only `<stdint.h>`). Both
produce the same output, bit for bit.

```
gray image ──► 3×3 mean ──► flat background ──► Otsu ──► remove what ──► remove ──► box without ──► OR reduction ──► shear ──► center of ──► 14×14 (0..4)
 (W×H, 8 bits)  (noise)      (lighting)         threshold crosses image   far blobs  the outer 1 %   to 20            deskew    mass         2×2 count
                                                                                                       │
                       digit + margin ◄── argmax ◄── layer 2 (int8) ◄── ReLU ◄── ternary layer 1
                                                      256×10             0..255     196×256, popcount
```

---

## 1. Otsu's threshold

We want to split the pixels into two classes, background (`≤ t`) and ink
(`> t`), without fixing a threshold by hand, because the camera lighting changes.

Let `h[v]` be the histogram of the values `v = 0..255`, `N = Σ h[v]` and
`S = Σ v·h[v]`. For a threshold `t`:

```
w0 = Σ_{v≤t} h[v]        s0 = Σ_{v≤t} v·h[v]        μ0 = s0 / w0
w1 = N − w0              s1 = S − s0                 μ1 = s1 / w1
```

Otsu chooses the `t` that maximizes the **between**-class variance,

```
σ²_B(t) = (w0·w1 / N²) · (μ0 − μ1)²
```

which is equivalent to minimizing the variance **within** each class, because
the total variance `σ² = σ²_W + σ²_B` does not depend on `t`.

To avoid divisions inside the loop, the difference of means is rewritten:

```
μ0 − μ1 = (s0·w1 − s1·w0) / (w0·w1)
        = (s0·(N − w0) − (S − s0)·w0) / (w0·w1)
        = (s0·N − S·w0) / (w0·w1)
```

and therefore

```
σ²_B(t) · N² = (s0·N − S·w0)² / (w0·w1)
```

The numerator `s0·N − S·w0` is an exact integer (it fits in 64 bits for any
camera image). Only the final ratio is computed in IEEE 754 double precision,
which gives the same result in Python and in C. The cost is one pass over the
image for the histogram and 256 iterations for the threshold.

---

## 2. Cleanup before the threshold, and a robust box

Otsu assumes a histogram with two hills, ink and paper. With a camera this
stops being true for two reasons, measured on simulated 96 × 96 photos
(section 12):

* **Uneven lighting.** If the paper is brighter on one side than on the other,
  its histogram widens. Since the ink covers little area, the split that
  maximizes `σ²_B` can cut **the paper itself** in two. In 18 % of the photos
  more than 30 % of the image was marked as ink.
* **Sensor noise.** A few paper pixels land above the threshold, far from the
  digit. One is enough for the bounding box to span the whole image, and the
  digit shrinks when rescaled.

They are fixed with integer steps.

**a) 3 × 3 mean.** `s = ⌊(sum of the 3 × 3 neighborhood) / 9⌋`, with replicated
borders. Averaging 9 pixels divides the standard deviation of independent noise
by `√9 = 3`.

**b) Flat background.** The local mean over a `(2r+1)²` window, with
`r = max(2, ⌊max(W, H)/6⌋)`, is subtracted and the result is re-centered on 128:

```
f(y, x) = clamp( s(y, x) − ⌊ Σ_window s / area ⌋ + 128, 0, 255 )
```

If the lighting varies slowly, `s ≈ paper(y, x) + stroke`, and the local mean
estimates `paper(y, x)`. Subtracting it leaves the paper close to 128 across the
whole image and the histogram has two hills again. The window must be much
larger than the stroke width, so that the stroke does not erase itself, and much
smaller than the image, to follow the gradient. 1/7, 1/4 and 2/5 of the side
gave results within the measurement error; one sixth sits in the middle.

Each window sum is obtained in `O(1)` with running sums. The sum of each column
over the window rows is kept: moving down one row adds the incoming row and
subtracts the outgoing one. With those column sums, a horizontal running sum
gives the whole window. One array of `W` integers is enough, and the sums are
identical to those of the integral image used by the Python version.

**c) Box without the outer 1 %.** Instead of the first and last ink pixel, the
projections `P_row(y) = Σ_x ink(y, x)` and `P_col(x)` and their cumulative sums
are used. The box starts where 1 % of the ink is exceeded and ends where 99 % is
reached:

```
y0 = min{ y : 1000·Σ_{y'≤y} P_row(y') > 10·total }
y1 = min{ y : 1000·Σ_{y'≤y} P_row(y') ≥ 990·total }
```

An isolated speck contributes much less than 1 % of the ink, so it no longer
moves the box. If a digit has fewer than 100 ink pixels, the rule returns
exactly the ordinary box.

Effect of each step on the simulated photos (8-epoch model, 2 000 photos,
measurement error ≈ ±0.5 points):

| Preprocessing | MNIST | 96 × 96 photos |
|---|---|---|
| Plain Otsu + ordinary box | 98.2 % | 79.8 % |
| + box without the outer 1 % | 98.0 % | 82.6 % |
| + 3 × 3 mean | 97.8 % | 84.9 % |
| + flat background (without 3 × 3 mean) | 97.8 % | 90.6 % |
| **3 × 3 mean + flat background + robust box** | **97.9 %** | **94.1 %** |

The flat background contributes the most, and the 3 × 3 mean helps it work
better. On MNIST the cost is a few tenths, of the order of the variation
between training seeds.

**d) Empty sheet.** Otsu always returns a threshold, even if the image is only
paper and noise. To detect it, the distance between the two class means is
compared with a minimum of `C = 12` gray levels, without dividing:

```
μ1 − μ0 ≥ C   ⟺   s1·w0 − s0·w1 ≥ C·w0·w1
```

On the simulated photos that distance is 22 or more for 99 % of the photos with
a digit and never above 6 on the empty sheets. With `C = 12` all 200 empty test
sheets were recognized as empty. When there is no contrast,
`digits_preprocess` returns 0 and the network is not called.

**e) Whatever crosses the image is not the digit.** In the first real photo the
sheet did not fill the frame. The sheet edge and the dark table became a strip
of "ink" from top to bottom, the box included it and the network answered 6. The
rule: every ink blob (8-neighborhood) that touches the border is traversed, and
removed if it touches **two or more sides** of the image. A sheet edge, a table
edge or a shadow crosses the image; a digit touches at most one side, with a
tip. A first version removed everything touching the border: it altered 99 of
the 10 000 MNIST images and removed the 5 in the photo, which touched the right
side. With "two sides" no MNIST image changes, 1 of 2 000 simulated photos
changes, and the real photo gives 5.

The traversal uses a queue of 16-bit indices, with no recursion. Each blob is
traversed completely and then the decision is taken. Since blobs are disjoint,
the result does not depend on the order and C and Python match bit for bit.

**f) Whatever is far from the digit is not the digit either.** With a notebook,
the spiral holes and the margin line came into the frame broken into pieces. No
piece touched two sides, so the previous rule did not remove them. The network
saw a vertical bar to the left of the 9 and answered 4, which is exactly that
shape. In 15 seconds of video, 29 of 65 frames came out as 4.

The rule: the largest blob is the digit. With `L` the longer side of its box and
`d` the distance from another blob to that box (the larger of the row and column
gaps), the blob joins the digit if

```
3·d ≤ L      (it is close)      or      8·size ≥ size of the main blob      (it is large)
```

Joining grows the box, which may bring other blobs within reach, so this repeats
until nothing changes. Blobs that never join are removed. Since the box only
grows and each blob's size is fixed, the final set does not depend on the order
in which blobs are visited: it is the smallest closed set containing the main
blob. If two blobs tie in size, the main one is the first in reading order.

The first condition keeps the separate strokes of one digit (the bar of a 5, a
two-stroke 4). The second one was needed because, without it, a thinned stroke
that breaks in two lost one half: the larger half was taken as the digit, its
`L` was half the real one and the other half was "far". (An even earlier version,
with a fixed box and the same `3·d ≤ L`, had the problem more strongly: it
changed 20 MNIST images instead of 3.) Measured without retraining:

| Rule | MNIST | Perturbed MNIST | Simulated photos | Real frames (135) |
|---|---|---|---|---|
| without the rule | 98.15 % | 95.64 % | 95.80 % | 76.3 % (9: 0.77) |
| distance only, growing box, 3·d ≤ L | 98.12 % | 94.53 % | 95.45 % | 85.2 % (9: 1.00) |
| **distance or size ≥ 1/8** | **98.15 %** | **95.61 %** | **95.85 %** | **85.2 % (9: 1.00)** |

(The perturbed MNIST of this table uses other perturbation seeds than the one in
section 12.) The final rule costs nothing on MNIST or on the simulated photos
and fixes all the 9s with the spiral in view. On the XIAO it adds about 3 ms to
the preprocessing of the camera crop. C uses two passes with the same queue: the
first one marks all blobs and finds the largest; the following ones join the
close blobs, alternating the mark of the pending ones, until a pass with no
changes. Python labels the blobs by propagating the largest label in the 3 × 3
neighborhood, which yields the same blobs.

---

## 3. Rescaling to a longer side of 20 pixels

MNIST was built by fitting each digit into a 20 × 20 box that keeps the aspect
ratio and centering it in a 28 × 28 field. We repeat that convention so the
network sees the same thing with any camera and at any distance.

If the box is `h × w` and `L = max(h, w)`, the rescaled digit is

```
nh = round(20·h / L)       nw = round(20·w / L)
```

Target pixel `d` covers the strip of sources

```
cell(d) = [ ⌊d·L / 20⌋ , ⌊(d+1)·L / 20⌋ )
```

and is ink if **any** pixel of its cell is: a logical OR, or binary "max
pooling". If the cell is empty, because a small digit is being enlarged, it
takes its first source. The last cell reaches the edge of the box. Everything is
integer: `round(a/b)` is implemented as `rdiv(a, b)`, division rounding to
nearest with ties away from zero.

Why not nearest neighbor? The first version took only the center pixel of each
cell. With the real camera it failed: a marker stroke is about 4 pixels wide on
a 100-pixel digit, that is, 0.8 pixels after reducing to 20. With one sample per
cell the stroke came out dotted and the network saw loose dots instead of
lines. With the OR, a stroke of any width leaves at least one marked cell in
each row or column it crosses, so the reduced stroke never breaks. Also, each
source pixel is read only once, because the cells do not overlap.

| Real XIAO photo (a marker 5) | Nearest neighbor | OR reduction |
|---|---|---|
| centered 5 | 5, margin ≈ 1 000–1 300 | **5, margin 2 593** |
| 5 with the sheet edge visible | 5, margin 964 | **5, margin 1 135** |

---

## 4. Shear deskew with moments

People write with different slants. A slanted digit is, approximately, the
upright digit under a **horizontal shear**:

```
x' = x − α·(y − ȳ)        y' = y
```

`α` is chosen so that, after the shear, `x'` has no correlation with `y` (the
stroke does not drift sideways as it goes up):

```
cov(x', y) = cov(x, y) − α·var(y) = 0     ⟹     α = cov(x, y) / var(y)
```

With `N` ink pixels and the sums `Σx, Σy, Σxy, Σy²`:

```
α = (N·Σxy − Σx·Σy) / (N·Σy² − (Σy)²) = num / den
```

The shift of row `y` is `α·(y − ȳ) = num·(N·y − Σy) / (den·N)`, rounded with
`rdiv`: one integer division per row, no floating point. The shift is limited
to ±20 columns for safety.

---

## 5. Centering by center of mass

The integer center of mass `(cx, cy) = (rdiv(Σx, N), rdiv(Σy, N))` of the
deskewed ink is computed and translated to `(14, 14)` of the 28 × 28 field. The
center of mass is more stable than the center of the box, because a single
extreme pixel does not move it.

---

## 6. 2 × 2 count reduction

The binary 28 × 28 field is split into 196 blocks of 2 × 2, and each input is
the number of ink pixels in its block:

```
x_i ∈ {0, 1, 2, 3, 4}       (3 bits)
```

The count keeps "how much ink" information that a binarization would lose and
reduces the input to one quarter. In tests with a floating-point network, going
from 28 × 28 to 14 × 14 with deskewing cost less than one point of accuracy, and
the deskewing recovered more than was lost.

---

## 7. The network: 196 → 256 → 10

```
z = Tᵀ·x + b1          (layer 1, T ∈ {−1, 0, +1}^{196×256})
h = min(ReLU(z), 255)
s = W2ᵀ·h + b2         (layer 2, 8-bit integer W2)
digit = argmax(s)
```

### 7.1 Training: softmax and cross-entropy

With `p = softmax(s)` and the one-hot label `y`, the loss is
`L = −Σ_k y_k·log p_k`. Its gradient with respect to the scores is

```
∂L/∂s_k = p_k − y_k
```

because `∂ log p_c / ∂s_k = [k = c] − p_k`. From there backpropagation is the
chain rule: `∂L/∂W2 = hᵀ·(p − y)`, `∂L/∂h = (p − y)·W2ᵀ`, and the ReLU lets the
gradient through only where `z > 0`. Optimization uses Adam and a learning rate
with cosine decay. Everything is written by hand with NumPy in
`python/ternary_net.py`.

### 7.2 Ternary weights (Ternary Weight Networks)

Each neuron `j` of layer 1 is approximated as `w_j ≈ α_j·t_j` with
`t_j ∈ {−1, 0, +1}^{196}` and `α_j > 0`. We minimize the approximation error

```
E(α, t) = ‖w − α·t‖² = Σ_i (w_i − α·t_i)²
```

If `t_i = sign(w_i)·[|w_i| > Δ]`, the active set is `I_Δ = {i : |w_i| > Δ}` and

```
E = Σ_{i∈I_Δ} (|w_i| − α)² + Σ_{i∉I_Δ} w_i²
∂E/∂α = 0   ⟹   α* = (1/|I_Δ|)·Σ_{i∈I_Δ} |w_i|
```

that is, `α` is the mean of the surviving magnitudes. Substituting `α*`, the
optimal threshold maximizes `(Σ_{I_Δ} |w_i|)² / |I_Δ|`. It has no closed form;
for uniform weights the optimum is `Δ* = 0.67·E|w|` and for normal weights
`0.77·E|w|`, so the practical rule `Δ ≈ 0.7·E|w|` (Li, Zhang and Liu, 2016) is
used. For the trained latent weights, whose tails are heavier, the optimum would
be closer to `0.94·E|w|`; this does not matter, because training adapts to the
rule in use and the same rule is applied on export. With this rule 48.7 % of the
layer-1 weights of the final model are zero.

### 7.3 Straight-through estimator

The function that rounds to `{−1, 0, +1}` has zero derivative almost everywhere,
so no gradient could pass through it. Real-valued "latent" weights `W1` are
kept; the forward pass uses `α·T(W1)` and the backward pass pretends the
ternarization is the identity:

```
∂L/∂W1 ≈ ∂L/∂(α·T) = xᵀ·g1
```

The latent weights accumulate small changes until one of them crosses the
threshold `Δ` and changes its ternary value.

### 7.4 From the real-valued model to the integer model

The ReLU is positively homogeneous: `ReLU(α·u) = α·ReLU(u)` for `α > 0`. Hence

```
h_j = ReLU(α_j·(t_j·x) + b_j) = α_j · ReLU(t_j·x + b_j/α_j)
```

and the scale `α_j` can be **moved into layer 2**, multiplying row `j` of `W2`.
Layer 1 becomes `z_j = t_j·x + B1_j` with `B1_j = round(b_j/α_j)`: only
additions and subtractions of small integers.

Layer 2 is quantized with one scale `c = max|W2·α| / 127`:
`W2q = round(W2·α / c)` and `B2 = round(b2 / c)`. Since `argmax(c·s) = argmax(s)`
for `c > 0`, **the scale is never needed** on the microcontroller.

Finally `h` saturates at 255 (8 bits). On the MNIST test images the maximum is
far smaller, so the saturation only protects against anomalous inputs. The
integer network agrees with the floating-point ternary network on 99.92 % of the
MNIST test images.

---

## 8. Layer 1 with bit planes and popcount

The input is 0..4, so it is written in binary with 3 bit planes:

```
x_i = x_i⁽⁰⁾ + 2·x_i⁽¹⁾ + 4·x_i⁽²⁾        x_i⁽ᵖ⁾ ∈ {0, 1}
```

For neuron `j` two 196-bit masks are stored: `POS_j` (weights +1) and `NEG_j`
(weights −1). Then

```
t_j·x = Σ_{i∈POS_j} x_i − Σ_{i∈NEG_j} x_i
      = Σ_p 2ᵖ · ( Σ_{i∈POS_j} x_i⁽ᵖ⁾ − Σ_{i∈NEG_j} x_i⁽ᵖ⁾ )
      = Σ_p 2ᵖ · ( popcount(POS_j ∧ X⁽ᵖ⁾) − popcount(NEG_j ∧ X⁽ᵖ⁾) )
```

where `X⁽ᵖ⁾` is the 196-bit mask of plane `p`. With 32-bit words each mask takes
7 words. One neuron costs 3 planes × 7 words × 2 = **42 popcounts** of 32 bits,
with no multiplication. The popcount uses the classic parallel sum (SWAR) of
about 12 operations, with no tables.

---

## 9. Cost and memory

| Part | Size |
|---|---|
| `POS` and `NEG` masks (256 × 7 × 4 B × 2) | 14 336 B |
| `B1` biases (int16) | 512 B |
| `W2` (256 × 10, int8) | 2 560 B |
| `B2` (int32) | 40 B |
| **Total model** | **17 448 B ≈ 17 KiB** |

| Operation per image | Count |
|---|---|
| 32-bit popcounts (layer 1) | 256 × 42 = 10 752 |
| Multiply-accumulates (layer 2) | ≤ 256 × 10 = 2 560 (neurons with `h = 0` are skipped) |

On the XIAO ESP32S3 (240 MHz) the network takes 2.2 to 2.3 ms per image. The
first version used 128 neurons (8.5 KiB); section 13 explains why they were
doubled.

The model fits comfortably in the internal SRAM of the ESP32-S3 (512 KB) and in
the block RAM of any small FPGA. The preprocessing uses two 8-bit buffers of the
image size and the blob-traversal queue, with one 16-bit index per pixel: with
the default maximum of 160 × 160 that is 2 × 25.6 KB + 51.2 KB. For the camera
crop (116 × 116) it would be enough to define `DIG_MAX_WIDTH` and
`DIG_MAX_HEIGHT` as 116: 2 × 13.5 KB + 26.9 KB. The remaining buffers take less
than 3 KB.

---

## 10. Rejection by margin

Besides the digit, `digits_classify` returns the **margin**
`m = s_(1) − s_(2)`, the difference between the best and the second-best score.
A small margin means the network hesitates between two classes. Since the
scores are integers, the rule "show the digit only if `m ≥ m₀`" costs nothing
and lets the display show a dash when the image is not clear.

Calibration of the final model on the 2 000 simulated photos of
`camera_sim.py` (the median margin is 2 196 when correct and 375 when wrong):

| `m₀` | Photos accepted | Accuracy on the accepted |
|---|---|---|
| 0 | 100 % | 95.7 % |
| 200 | 98.0 % | 96.6 % |
| 400 | 94.5 % | 97.8 % |
| **600** | **90.8 %** | **98.7 %** |
| 1 000 | 84.5 % | 99.1 % |
| 1 500 | 72.1 % | 99.7 % |

The camera sketch uses `m₀ = 600` and also requires the same digit in 3
consecutive frames before showing it. This exploits the fact that the camera
delivers several frames per second. The threshold was calibrated on simulated
photos, never on the real test sheet.

---

## 11. Towards the FPGA

The whole algorithm is low-bit integer arithmetic, which makes it natural in
hardware:

* **3 × 3 mean and flat background**: window filters. In streaming form they
  need 2 line buffers for the 3 × 3 mean and `2r + 1` lines for the local mean,
  plus one accumulator per column.
* **Histogram and projections**: accumulated while pixels arrive. To avoid
  storing the whole frame, the Otsu threshold of the previous frame can serve
  the current one (the scene changes little between frames); this must be
  measured again, since it changes the result.
* **Blob removal**: the irregular part. In C it is a breadth-first search over
  the mask; in hardware it needs either a state machine doing the same over the
  stored 1-bit mask (116 × 116 bits = 1.7 KB) or a two-pass row-based
  connected-component labeling.
* **Moments**: five accumulators (`N, Σx, Σy, Σxy, Σy²`) over the 20 × 20 digit
  and one division per row.
* **Layer 1**: each neuron is an AND of 196 bits followed by an adder tree
  (popcount). A simple architecture processes one neuron per clock: 6 popcount
  trees (3 planes × POS/NEG).
* **Layer 2**: 10 products of 8 × 8 bits per neuron, accumulated in 10
  registers. One neuron per clock means 256 clocks per image, about 5 µs at
  50 MHz.
* **Register widths** from the worst case of the weights:
  `|z_j| ≤ 4·Σ_i|t_ij| + |B1_j| ≤ 478` (10 signed bits) and
  `|s_k| ≤ 255·Σ_j|W2_jk| + |B2_k| ≤ 1 195 295` (22 signed bits). With these
  widths the network cannot overflow on any input.
* **Weight memory**: 256 × 392 bits of masks + 256 × 16 bits of `B1` +
  256 × 80 bits of `W2` + 10 × 32 bits of `B2` = 125 248 bits.
* **Output**: a chained comparator for the argmax and margin, and a 7-segment
  decoder for the display (with a dash for "no digit / not sure").

---

## 12. Measured results

Final model: 196 → 256 → 10, 15 epochs, 240 000 examples: the 60 000 MNIST
training images, 2 augmented copies (rotations of ±12°, scale 0.85 to 1.15 and
thicker or thinner stroke) and 1 augmented copy with the stroke reduced to
1 pixel (section 13.3). Trained with the full preprocessing, including the
far-blob rule (section 2f). Everything is evaluated with integer arithmetic,
exactly as it runs on the microcontroller. Training is reproducible: running
`python/train.py` again yields exactly the same weights.

| Test set | Accuracy |
|---|---|
| MNIST, 10 000 test images | **98.43 %** |
| MNIST test with the same random perturbations | 95.71 % |
| MNIST test with a 1-pixel stroke | 95.56 % |
| 2 000 simulated 96 × 96 photos (paper, dark ink, uneven lighting, noise) | **95.65 %** |
| 146 development frames from the XIAO camera (section 13) | 91.8 % |
| Held-out sheet B: 18 frames of 4 and 12 of 9 (section 13.6) | 76.7 % |

The simulated photos (`python/camera_sim.py`) place a perturbed MNIST test digit,
enlarged 1.6 to 3 times, at a random position on paper of brightness 150 to 230.
The paper has a gradient of up to ±40 on each axis, the ink a brightness of 20
to 90 and the Gaussian noise a σ of 2 to 10. **They do not replace the real
camera**: they are a stress test for the preprocessing.

Verification of the C implementation: **0 differences** with Python, both in
the preprocessing and in the prediction, on 12 200 test images (including 200
empty sheets, all recognized as empty). Checked twice: on a PC with
`c/test_pc.c` and on the XIAO itself with `arduino/verify_xiao`, which repeats
the computation on 160 test vectors stored in the sketch.

Time measured on the XIAO ESP32S3 (240 MHz, `arduino/verify_xiao`):

| Step | 28 × 28 | 96 × 96 |
|---|---|---|
| Preprocessing | 3.00 ms | 16.2 ms |
| Network (256 neurons) | 2.2 ms | 2.3 ms |

With the camera (116 × 116 crop) the preprocessing takes about 23 ms and the
network 2.4 ms: almost 40 frames per second of computation. The far-blob rule
(section 2f) added about 3 ms to the preprocessing. The preprocessing of a large
image is dominated by the 3 × 3 mean, which reads 9 pixels per pixel; if needed,
it can be split into a horizontal and a vertical sum that give the same integer
result.

---

## 13. Tests with the real camera

### 13.1 Setup

The XIAO ESP32S3 Sense camera delivers 160 × 120 (QQVGA) grayscale frames. The
`arduino/digit_camera` sketch analyzes the central 116 × 116 square. It leaves
out `SENSOR_EDGE = 2` pixels on each edge because the first sensor row comes out
about 40 levels darker than the rest: Otsu took it for ink and, since it crosses
the image, it also distorted the digit's box.

To see what the camera sees while aiming, `tools/camera_viewer.py` puts the
XIAO in streaming mode (command `s`) and shows the image and the reading about 6
times per second. At first the viewer did not refresh: the sketch wrote each
pixel with its own `printf` (14 400 writes per image) and the USB port could not
keep up. Sending one row per write fixed it.

The display only shows a digit when the margin is at least 600 **and** the same
digit comes out in 3 consecutive frames; otherwise it shows `-`. A blurry frame
or an ambiguous digit produces a dash instead of a wrong number.

### 13.2 First round: the marker stroke

For digits written with a marker on white paper, the stroke is about 1 pixel
wide after reducing to 20 × 20, while in MNIST it is 2 to 3. This first broke
the rescaling: with nearest neighbor the thin stroke came out dotted. The OR
reduction (section 3) fixed it, because a cell is ink if any of its source
pixels is.

With that fix and the 128-neuron model, 0, 1, 2 and 7 came out right or as `-`;
3, 5, 6, 8 and 9 almost always right; 4 was read as 9.

### 13.3 Training with a thin stroke

To make the network know the 1-pixel stroke, one more copy of MNIST was added:
each digit is augmented and, at the 20 × 20 stage, thinned with the Zhang–Suen
algorithm (1984). It removes, in two sub-steps, the contour pixels that satisfy
`2 ≤ B ≤ 6` (B = ink neighbors), `A = 1` (A = 0 → 1 transitions around the 8
neighbors) and are not an end point that would break the stroke, and repeats
until nothing changes. It is only used to generate training data: the
microcontroller never runs it. With this copy the accuracy on thinned MNIST
rose from 89.8 % to 94.5 % (128 neurons).

Two alternatives were tried and discarded:

* **Thinning on the device too and re-thickening to a fixed width** (with a
  3 × 3 cross or square), so every digit reaches the network with the same
  thickness. MNIST accuracy dropped to 96.3–96.5 % and real frames got worse
  (80 % against 90 % for the base model, on that test set). The skeleton
  amplifies the irregularities of the stroke.
* **Binary 28 × 28 input** instead of 14 × 14 with 0..4 counts, so as not to
  lose detail of the thin stroke: it helped little (next table) and quadruples
  layer 1.

### 13.4 Resolution versus network size

Comparison with 3 seeds each on 94 real frames captured by the XIAO (all digits,
with more frames of 4 and 9). The "4" and "9" columns are the fraction of frames
of that digit read correctly:

| Variant | Real frames | 4 | 9 | MNIST |
|---|---|---|---|---|
| 14 × 14, 128 neurons | 72.3 % | 0.38 | 0.75 | 97.67 % |
| 28 × 28 binary, 128 neurons | 74.1 % | 0.37 | 0.82 | 97.94 % |
| **14 × 14, 256 neurons** | **78.4 %** | **0.47** | **0.78** | **98.07 %** |

Doubling the neurons helped more than quadrupling the resolution, and costs
less: a 17 KiB model and 2.2 ms instead of 4 times layer 1. That is why the final
model uses 256 neurons. Seeds vary a lot on the real frames (few and very
similar), so the seed of the final model was **not** chosen by its result on
those frames: choosing it that way would fit the model to the test set and give
an optimistic number.

### 13.5 Per-digit result of the final model

All the development frames captured during the previous tests (146, with more
frames of 4 and 9, the hard ones), with the final model. "Accepted" are the ones
that pass the margin of 600:

| Digit | Frames | Correct | Correct and accepted | Wrong and accepted | Errors |
|---|---|---|---|---|---|
| 0 | 1 | 1 | 1 | 0 | |
| 1 | 1 | 1 | 1 | 0 | |
| 2 | 1 | 1 | 1 | 0 | |
| 3 | 1 | 1 | 1 | 0 | |
| 4 | 43 | 32 | 22 | 0 | 11 as 9 |
| 5 | 13 | 13 | 13 | 0 | |
| 6 | 8 | 8 | 8 | 0 | |
| 7 | 10 | 10 | 10 | 0 | |
| 8 | 9 | 9 | 9 | 0 | |
| 9 | 59 | 58 | 53 | 0 | 1 as 4 |

No error passes the margin: on these frames the display would have shown `-`
instead of a wrong number.

These 146 frames are not a random sample: many frames are almost identical
(same digit, same sheet), and the far-blob rule (2f) was designed after seeing
the failures of the 9. So the 91.8 % describes these captures, not the accuracy
to expect with any handwriting. The honest measurement is the one in
section 13.6.

### 13.6 Own samples: the closed-triangle 4

To measure without cheating, two sheets were written separately: **sheet A**
(about 10 fours and 10 nines in all the usual shapes) for training, and
**sheet B** (4 fours and 4 nines, written later without looking at A) only for
measuring. `tools/capture_samples.py` saves the viewer's frames while the camera
moves from one digit to the next, with two filters:

* the digit must be **complete**: after cleanup, its ink does not touch the
  image border. If it does, the digit is cut or a piece of its neighbor got
  attached. In the first pass, with the camera far away, 91 of 126 frames had a
  piece of the neighboring digit; bringing the camera closer (the digit at half
  the image height) removed the problem;
* its 14 × 14 input must differ from that of the previous saved frame.

Result: 91 frames of 4 and 73 of 9 for training (`data/camera/sheet_a`), 18 of 4
and 12 of 9 for measuring (`data/camera/sheet_b`). The own photos entered
training with 30 augmented copies each (`python/photos.py`: rotation, scale and
thickness on the photo, extending the border with paper before rotating), about
4 900 examples next to the 240 000 from MNIST. Same seed in both trainings:

| Training | MNIST | Simulated | Sheet B: 4 | Sheet B: 9 | 146 dev frames |
|---|---|---|---|---|---|
| **MNIST only (final model)** | **98.43 %** | **95.65 %** | **12/18** | 11/12 | **91.8 %** |
| MNIST + own photos | 98.08 % | 95.20 % | 11/18 | 12/12 | 91.8 % |

The own photos **did not help**, and cost a few tenths on MNIST and on the
simulated photos, so the final model does not use them (`SHEET_A_COPIES = 0`
in `python/train.py`). The 4s that fail are all of one kind: the **closed-
triangle 4**, whose diagonal reaches the top of the vertical stroke. At 14 × 14
it is a closed loop on top and a vertical stroke below, just like a 9. The only
difference is the tip of the horizontal bar sticking out to the right of the
vertical stroke, which at 14 × 14 is one or two cells. Sheet A had only 2 or 3
of those 4s, very few compared to MNIST. Open 4s and those with a clearly
protruding bar are read correctly by every model. Three of the six failing
frames pass the margin of 600 as 9, so the display can show a 9 for this kind
of 4.

The final model is the one trained on MNIST only **with rule 2f active**: it is
better than the previous one on MNIST (98.43 % against 98.15 %) and on the 146
development frames (91.8 % against 86.3 %). It is a single seed, and the
variation between seeds is a few tenths on MNIST and several points on the real
frames, so part of that improvement may be luck.

## References

* N. Otsu, "A threshold selection method from gray-level histograms", *IEEE
  Trans. SMC*, 1979.
* F. Li, B. Zhang, B. Liu, "Ternary Weight Networks", arXiv:1605.04711, 2016.
* Y. Bengio, N. Léonard, A. Courville, "Estimating or propagating gradients
  through stochastic neurons for conditional computation", arXiv:1308.3432, 2013.
* Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, "Gradient-based learning applied
  to document recognition", *Proc. IEEE*, 1998.
* T. Y. Zhang, C. Y. Suen, "A fast parallel algorithm for thinning digital
  patterns", *Commun. ACM*, 1984.
* D. P. Kingma, J. Ba, "Adam: A method for stochastic optimization", ICLR 2015.

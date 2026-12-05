/*
 * JavaScript port of python/preprocess.py and of the integer inference of
 * python/ternary_net.py. It is bit-exact with the Python reference (and so
 * with c/digits.c): same integer arithmetic, same rounding, same Otsu
 * comparison in double precision. Every intermediate value is an integer far
 * below 2^53, so JavaScript numbers represent it exactly.
 */
(function (root) {
  "use strict";
  const SIDE = 20, FIELD = 28, OUT = 14, BG_RADIUS = 6, TRIM = 10;
  const MIN_CONTRAST = 12, FAR = 3, LARGE = 8, H_MAX = 255;

  // Division rounding to nearest, ties away from zero (b > 0).
  function rdiv(a, b) {
    const h = Math.floor(b / 2);
    return a >= 0 ? Math.floor((a + h) / b) : -Math.floor((-a + h) / b);
  }

  function otsuThreshold(hist) {
    let N = 0, S = 0;
    for (let t = 0; t < 256; t++) { N += hist[t]; S += t * hist[t]; }
    let w0 = 0, s0 = 0, best = -1, tBest = 0;
    for (let t = 0; t < 256; t++) {
      w0 += hist[t]; s0 += t * hist[t];
      const w1 = N - w0;
      if (w0 === 0 || w1 === 0) continue;
      const num = s0 * N - S * w0;
      const v = num * num / (w0 * w1);
      if (v > best) { best = v; tBest = t; }
    }
    return tBest;
  }

  function smooth(v, w, h) {                       // 3 × 3 mean, replicated borders
    const o = new Int32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let s = 0;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = Math.min(Math.max(y + dy, 0), h - 1);
        for (let dx = -1; dx <= 1; dx++) s += v[yy * w + Math.min(Math.max(x + dx, 0), w - 1)];
      }
      o[y * w + x] = Math.floor(s / 9);
    }
    return o;
  }

  function flatten(v, w, h) {                      // v − local mean + 128, clipped
    const r = Math.max(2, Math.floor(Math.max(w, h) / BG_RADIUS));
    const I = new Float64Array((w + 1) * (h + 1));
    for (let y = 0; y < h; y++) {
      let row = 0;
      for (let x = 0; x < w; x++) {
        row += v[y * w + x];
        I[(y + 1) * (w + 1) + x + 1] = I[y * (w + 1) + x + 1] + row;
      }
    }
    const o = new Int32Array(w * h);
    for (let y = 0; y < h; y++) {
      const y0 = Math.max(y - r, 0), y1 = Math.min(y + r + 1, h);
      for (let x = 0; x < w; x++) {
        const x0 = Math.max(x - r, 0), x1 = Math.min(x + r + 1, w);
        const S = I[y1 * (w + 1) + x1] - I[y0 * (w + 1) + x1] - I[y1 * (w + 1) + x0] + I[y0 * (w + 1) + x0];
        const mean = Math.floor(S / ((y1 - y0) * (x1 - x0)));
        o[y * w + x] = Math.min(255, Math.max(0, v[y * w + x] - mean + 128));
      }
    }
    return o;
  }

  function hasContrast(hist, t) {
    let w0 = 0, w1 = 0, s0 = 0, s1 = 0;
    for (let v = 0; v < 256; v++) {
      if (v <= t) { w0 += hist[v]; s0 += v * hist[v]; } else { w1 += hist[v]; s1 += v * hist[v]; }
    }
    return w0 > 0 && w1 > 0 && s1 * w0 - s0 * w1 >= MIN_CONTRAST * w0 * w1;
  }

  // Blobs (8-neighborhood) of a mask, traversed with a queue.
  function blobsOf(mask, w, h, onlyFrom) {
    const seen = new Uint8Array(w * h), out = [];
    const seeds = onlyFrom || null;
    const n = seeds ? seeds.length : w * h;
    for (let q = 0; q < n; q++) {
      const s = seeds ? seeds[q] : q;
      if (!mask[s] || seen[s]) continue;
      seen[s] = 1;
      const pix = [s];
      let y0 = h, y1 = -1, x0 = w, x1 = -1, first = s, sides = 0;
      for (let k = 0; k < pix.length; k++) {
        const p = pix[k], y = Math.floor(p / w), x = p - y * w;
        if (p < first) first = p;
        if (y < y0) y0 = y; if (y > y1) y1 = y; if (x < x0) x0 = x; if (x > x1) x1 = x;
        sides |= (y === 0 ? 1 : 0) | (y === h - 1 ? 2 : 0) | (x === 0 ? 4 : 0) | (x === w - 1 ? 8 : 0);
        for (let yy = y - 1; yy <= y + 1; yy++) {
          if (yy < 0 || yy >= h) continue;
          for (let xx = x - 1; xx <= x + 1; xx++) {
            if (xx < 0 || xx >= w) continue;
            const i = yy * w + xx;
            if (mask[i] && !seen[i]) { seen[i] = 1; pix.push(i); }
          }
        }
      }
      out.push({ size: pix.length, first, y0, y1, x0, x1, sides, pix });
    }
    return out;
  }

  function removeBorder(ink, w, h) {               // blobs touching ≥ 2 sides of the image
    const seeds = [];
    for (let i = 0; i < w * h; i++) {
      const y = Math.floor(i / w), x = i - y * w;
      if (ink[i] && (y === 0 || y === h - 1 || x === 0 || x === w - 1)) seeds.push(i);
    }
    const out = ink.slice();
    for (const b of blobsOf(ink, w, h, seeds)) {
      let bits = 0;
      for (let s = b.sides; s; s >>= 1) bits += s & 1;
      if (bits >= 2) for (const p of b.pix) out[p] = 0;
    }
    return out;
  }

  function removeFar(ink, w, h) {                  // keep the digit and the blobs that can join it
    const blobs = blobsOf(ink, w, h, null);
    if (blobs.length < 2) return ink;
    let main = 0;
    for (let k = 1; k < blobs.length; k++) {
      const a = blobs[k], b = blobs[main];
      if (a.size > b.size || (a.size === b.size && a.first < b.first)) main = k;
    }
    const largest = blobs[main].size;
    let { y0: Y0, y1: Y1, x0: X0, x1: X1 } = blobs[main];
    let rest = blobs.filter((_, k) => k !== main), changed = true;
    while (changed) {
      changed = false;
      const far = [];
      for (const b of rest) {
        const d = Math.max(0, b.y0 - Y1, Y0 - b.y1, b.x0 - X1, X0 - b.x1);
        if (FAR * d <= Math.max(Y1 - Y0, X1 - X0) + 1 || LARGE * b.size >= largest) {
          Y0 = Math.min(Y0, b.y0); Y1 = Math.max(Y1, b.y1); X0 = Math.min(X0, b.x0); X1 = Math.max(X1, b.x1);
          changed = true;
        } else far.push(b);
      }
      rest = far;
    }
    const out = ink.slice();
    for (const b of rest) for (const p of b.pix) out[p] = 0;
    return out;
  }

  // Step 1: ink mask of the digit. Also returns the intermediate images for display.
  function digitInk(img, w, h, lightInk) {
    const v = new Int32Array(w * h);
    for (let i = 0; i < w * h; i++) v[i] = lightInk ? img[i] : 255 - img[i];
    const f = flatten(smooth(v, w, h), w, h);
    const hist = new Array(256).fill(0);
    for (let i = 0; i < w * h; i++) hist[f[i]]++;
    const t = otsuThreshold(hist);
    const raw = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) raw[i] = f[i] > t ? 1 : 0;
    if (!hasContrast(hist, t)) return { flat: f, raw, ink: new Uint8Array(w * h) };
    return { flat: f, raw, ink: removeFar(removeBorder(raw, w, h), w, h) };
  }

  function limits(proj, total) {
    let acc = 0, a = -1, b = -1;
    for (let i = 0; i < proj.length; i++) {
      acc += proj[i];
      if (a < 0 && acc * 1000 > total * TRIM) a = i;
      if (b < 0 && acc * 1000 >= total * (1000 - TRIM)) b = i;
    }
    return [Math.max(a, 0), Math.max(b, 0)];
  }

  // Full preprocessing: image (uint8, row-major) → 196 values 0..4.
  function preprocess(img, w, h, lightInk) {
    const st = digitInk(img, w, h, lightInk);
    const ink = st.ink, x14 = new Uint8Array(OUT * OUT);
    let total = 0;
    for (let i = 0; i < w * h; i++) total += ink[i];
    st.x = x14;
    if (total === 0) return st;
    const rows = new Array(h).fill(0), cols = new Array(w).fill(0);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (ink[y * w + x]) { rows[y]++; cols[x]++; }
    const [by0, by1] = limits(rows, total), [bx0, bx1] = limits(cols, total);
    const bh = by1 - by0 + 1, bw = bx1 - bx0 + 1, L = Math.max(bh, bw);
    const nh = Math.max(1, rdiv(bh * SIDE, L)), nw = Math.max(1, rdiv(bw * SIDE, L));
    // OR reduction (numpy reduceat semantics)
    const seg = (n, len) => {
      const idx = [];
      for (let i = 0; i < n; i++) idx.push(Math.floor(i * L / SIDE));
      return idx.map((s, i) => { const e = i + 1 < n ? idx[i + 1] : len; return [s, s < e ? e : s + 1]; });
    };
    const sy = seg(nh, bh), sx = seg(nw, bw);
    const b = new Uint8Array(nh * nw);
    for (let i = 0; i < nh; i++) for (let j = 0; j < nw; j++) {
      let on = 0;
      for (let y = sy[i][0]; y < sy[i][1] && !on; y++)
        for (let x = sx[j][0]; x < sx[j][1]; x++) if (ink[(by0 + y) * w + bx0 + x]) { on = 1; break; }
      b[i * nw + j] = on;
    }
    // integer moments and deskew
    let N = 0, Sx = 0, Sy = 0, Sxy = 0, Syy = 0;
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) if (b[y * nw + x]) {
      N++; Sx += x; Sy += y; Sxy += x * y; Syy += y * y;
    }
    if (N === 0) return st;
    const num = N * Sxy - Sx * Sy, den = N * Syy - Sy * Sy, width = nw + 2 * SIDE;
    const desk = new Uint8Array(nh * width);
    for (let y = 0; y < nh; y++) {
      let d = den > 0 ? rdiv(num * (N * y - Sy), den * N) : 0;
      d = Math.max(-SIDE, Math.min(SIDE, d));
      for (let x = 0; x < nw; x++) desk[y * width + SIDE - d + x] = b[y * nw + x];
    }
    // center of mass to (14, 14) and 2 × 2 count
    let M = 0, Ys = 0, Xs = 0;
    for (let y = 0; y < nh; y++) for (let x = 0; x < width; x++) if (desk[y * width + x]) { M++; Ys += y; Xs += x; }
    const cy = rdiv(Ys, M), cx = rdiv(Xs, M);
    const field = new Uint8Array(FIELD * FIELD);
    for (let y = 0; y < nh; y++) for (let x = 0; x < width; x++) if (desk[y * width + x]) {
      const yy = y + FIELD / 2 - cy, xx = x + FIELD / 2 - cx;
      if (yy >= 0 && yy < FIELD && xx >= 0 && xx < FIELD) field[yy * FIELD + xx] = 1;
    }
    for (let y = 0; y < OUT; y++) for (let x = 0; x < OUT; x++)
      x14[y * OUT + x] = field[2 * y * FIELD + 2 * x] + field[2 * y * FIELD + 2 * x + 1] +
                         field[(2 * y + 1) * FIELD + 2 * x] + field[(2 * y + 1) * FIELD + 2 * x + 1];
    st.field = field;
    return st;
  }

  // model: {T: string of 196·256 chars "-0+", B1: [256], W2: [256·10], B2: [10]}
  function loadModel(m) {
    const T = new Int8Array(m.T.length);
    for (let i = 0; i < T.length; i++) T[i] = m.T[i] === "+" ? 1 : m.T[i] === "-" ? -1 : 0;
    return { T, B1: Int32Array.from(m.B1), W2: Int8Array.from(m.W2), B2: Int32Array.from(m.B2), hidden: m.B1.length };
  }

  function infer(model, x) {
    const nh = model.hidden, h = new Int32Array(nh), logits = new Int32Array(10);
    for (let j = 0; j < nh; j++) {
      let s = model.B1[j];
      for (let i = 0; i < 196; i++) if (x[i]) s += x[i] * model.T[i * nh + j];
      h[j] = Math.min(H_MAX, Math.max(0, s));
    }
    for (let k = 0; k < 10; k++) {
      let s = model.B2[k];
      for (let j = 0; j < nh; j++) s += h[j] * model.W2[j * 10 + k];
      logits[k] = s;
    }
    let best = 0, second = -1;
    for (let k = 1; k < 10; k++) if (logits[k] > logits[best]) best = k;
    for (let k = 0; k < 10; k++) if (k !== best && (second < 0 || logits[k] > logits[second])) second = k;
    return { h, logits, pred: best, margin: logits[best] - logits[second] };
  }

  const api = { preprocess, digitInk, infer, loadModel, otsuThreshold, rdiv };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Digits = api;
})(this);

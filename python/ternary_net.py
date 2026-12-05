"""
196 → 256 → 10 neural network with ternary weights in the first layer.

* Layer 1: weights in {−1, 0, +1} with one scale α_j per neuron (Ternary Weight
  Networks, Li, Zhang and Liu, 2016). It is trained with the straight-through
  estimator: the forward pass uses the ternary weights and the gradient updates
  real-valued "latent" weights.
* On export, α_j is folded into layer 2 and the bias is expressed in integer
  input units, so layer 1 only adds and subtracts integers.
* Layer 2: 8-bit integer weights with one common scale; the scale does not
  change the argmax, so it is never needed.

Everything in NumPy, without machine-learning libraries.
"""
import numpy as np

INPUTS, HIDDEN, CLASSES = 196, 256, 10
H_MAX = 255        # the hidden activation saturates at 8 unsigned bits


def ternarize(W):
    """Δ_j = 0.7·E|w|; t = sign(w)·[|w| > Δ_j]; α_j = mean of |w| over the non-zeros."""
    delta = 0.7 * np.abs(W).mean(0, keepdims=True)
    T = (np.abs(W) > delta) * np.sign(W)
    active = T != 0
    alpha = (np.abs(W) * active).sum(0, keepdims=True) / np.maximum(active.sum(0, keepdims=True), 1)
    return T.astype(np.float32), alpha.astype(np.float32)


def train(X, y, hidden=HIDDEN, epochs=15, lr=2e-3, batch=128, seed=0, log=print):
    """X: (n, 196) with values 0..4; y: labels 0..9. Returns the real-valued parameters."""
    r = np.random.default_rng(seed)
    X = X.astype(np.float32)
    W1 = (r.standard_normal((INPUTS, hidden)) * np.sqrt(2 / INPUTS) / 4).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = (r.standard_normal((hidden, CLASSES)) * np.sqrt(1 / hidden)).astype(np.float32)
    b2 = np.zeros(CLASSES, np.float32)
    P = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in P]
    v = [np.zeros_like(p) for p in P]
    Y = np.eye(CLASSES, dtype=np.float32)[y]
    step = 0
    for epoch in range(epochs):
        lr_ep = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))           # cosine decay
        order = r.permutation(len(X))
        loss = 0.0
        for k in range(0, len(X), batch):
            i = order[k:k + batch]
            x, yy = X[i], Y[i]
            T, alpha = ternarize(W1)
            z1 = x @ (T * alpha) + b1
            a1 = np.maximum(z1, 0)
            z2 = a1 @ W2 + b2
            z2 -= z2.max(1, keepdims=True)
            p = np.exp(z2)
            p /= p.sum(1, keepdims=True)
            loss += -np.log(p[yy.astype(bool)] + 1e-12).sum()
            g2 = (p - yy) / len(i)                                         # ∂L/∂z2 of softmax + cross-entropy
            g1 = (g2 @ W2.T) * (z1 > 0)
            grads = [x.T @ g1, g1.sum(0), a1.T @ g2, g2.sum(0)]            # x.T @ g1: straight-through estimator
            step += 1
            for j, (p_, g) in enumerate(zip(P, grads)):                    # Adam
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                p_ -= lr_ep * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)
        log(f"epoch {epoch + 1:2d}/{epochs}: loss {loss / len(X):.4f}")
    return P


def export(P):
    """Turns the real-valued parameters into the integer model the microcontroller runs."""
    W1, b1, W2, b2 = P
    T, alpha = ternarize(W1)
    alpha = alpha.ravel()
    # α_j·(t_j·x) + b_j = α_j·(t_j·x + b_j/α_j)  and  ReLU(α·u) = α·ReLU(u) for α > 0
    B1 = np.round(b1 / alpha).astype(np.int32)
    W2a = W2 * alpha[:, None]                    # α_j now multiplies row j of layer 2
    scale = np.abs(W2a).max() / 127
    W2q = np.round(W2a / scale).astype(np.int8)
    B2 = np.round(b2 / scale).astype(np.int32)
    return {"T": T.astype(np.int8), "B1": B1, "W2": W2q, "B2": B2}


def infer(model, X):
    """Integer inference, identical to the C code. X: (n, 196) uint8. Returns (classes, logits)."""
    h = X.astype(np.int32) @ model["T"].astype(np.int32) + model["B1"]
    h = np.clip(h, 0, H_MAX)
    logits = h @ model["W2"].astype(np.int32) + model["B2"]
    return logits.argmax(1), logits

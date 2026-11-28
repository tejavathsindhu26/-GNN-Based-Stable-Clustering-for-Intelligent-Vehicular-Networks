"""Pure-NumPy GraphSAGE and Graph Auto-Encoder (no PyTorch needed).

GraphSAGE layer (paper Sec. 3.3, Hamilton et al. 2017):
    h_N(v) = MEAN_{u in N(v)} h_u^{(k-1)}                    (Aggregation)
    h_v^k  = sigma( W^k . CONCAT(h_v^{k-1}, h_N(v)) + b^k )   (Update)
Two layers, ReLU after layer 1, dropout, L2 weight decay, Adam optimiser.

Training is unsupervised (GraphSAGE loss): vehicles joined by a *persistent*
link (present in >= 90 % of the window's snapshots) are pulled together in
embedding space, random vehicle pairs are pushed apart. Because persistent links
are exactly what keeps a cluster connected, the embedding favours clusters
that stay connected for the whole window.
"""
from __future__ import annotations

import numpy as np


def mean_norm(A: np.ndarray) -> np.ndarray:
    """Row-normalised adjacency (mean aggregator, no self-loop)."""
    return A / np.maximum(A.sum(1, keepdims=True), 1.0)


def gcn_norm(A: np.ndarray) -> np.ndarray:
    """Symmetric normalisation  D^-1/2 (A+I) D^-1/2  used by the GAE baseline."""
    A_ = A + np.eye(len(A))
    d = A_.sum(1)
    return A_ / np.sqrt(d[:, None] * d[None, :])


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class Adam:
    def __init__(self, params, lr=0.01, wd=0.0, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.wd, self.b1, self.b2, self.eps, self.t = lr, wd, b1, b2, eps, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        self.t += 1
        for k in params:
            g = grads[k] + (self.wd * params[k] if k.startswith("W") else 0.0)   # L2 on weights
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def _l2norm_fwd(E):
    nrm = np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    return E / nrm, nrm


def _l2norm_bwd(dEn, En, nrm):
    return (dEn - En * (dEn * En).sum(1, keepdims=True)) / nrm


# --------------------------------------------------------------------------
class GraphSAGE:
    def __init__(self, in_dim, hidden=32, out_dim=16, lr=0.01, wd=1e-4, dropout=0.2, seed=0, scale=2.0):
        self.rng = np.random.default_rng(seed)
        r = self.rng

        def glorot(a, b):
            lim = np.sqrt(6.0 / (a + b))
            return r.uniform(-lim, lim, (a, b))

        self.p = {"W1": glorot(2 * in_dim, hidden), "b1": np.zeros(hidden),
                  "W2": glorot(2 * hidden, out_dim), "b2": np.zeros(out_dim)}
        self.opt = Adam(self.p, lr=lr, wd=wd)
        self.dropout = dropout
        self.scale = scale         # inverse temperature of the cosine similarity

    # ---- forward / backward ------------------------------------------------
    def forward(self, X, Am, train=False):
        p = self.p
        Z1 = np.hstack([X, Am @ X])                      # CONCAT(self, mean of neighbours)
        P1 = Z1 @ p["W1"] + p["b1"]
        H1 = np.maximum(P1, 0.0)                         # sigma = ReLU
        mask = 1.0
        if train and self.dropout > 0:
            mask = (self.rng.random(H1.shape) > self.dropout) / (1 - self.dropout)
        H1d = H1 * mask
        Z2 = np.hstack([H1d, Am @ H1d])
        E = Z2 @ p["W2"] + p["b2"]
        En, nrm = _l2norm_fwd(E)
        return En, (Z1, P1, mask, Z2, En, nrm, Am)

    def backward(self, dEn, cache):
        Z1, P1, mask, Z2, En, nrm, Am = cache
        p = self.p
        dE = _l2norm_bwd(dEn, En, nrm)
        g = {"W2": Z2.T @ dE, "b2": dE.sum(0)}
        dZ2 = dE @ p["W2"].T
        h = P1.shape[1]
        dH1d = dZ2[:, :h] + Am.T @ dZ2[:, h:]
        dP1 = dH1d * mask * (P1 > 0)
        g["W1"] = Z1.T @ dP1
        g["b1"] = dP1.sum(0)
        return g

    # ---- unsupervised loss on persistent links ---------------------------------
    def _pair_loss(self, En, pos, neg):
        u, v = pos
        a, b = neg
        s_pos = self.scale * (En[u] * En[v]).sum(1)
        s_neg = self.scale * (En[a] * En[b]).sum(1)
        loss = np.mean(np.logaddexp(0, -s_pos)) + np.mean(np.logaddexp(0, s_neg))
        dEn = np.zeros_like(En)
        gp = (-_sigmoid(-s_pos) * self.scale / len(u))[:, None]
        gn = (_sigmoid(s_neg) * self.scale / len(a))[:, None]
        np.add.at(dEn, u, gp * En[v]); np.add.at(dEn, v, gp * En[u])
        np.add.at(dEn, a, gn * En[b]); np.add.at(dEn, b, gn * En[a])
        return loss, dEn

    def fit(self, windows, epochs=80, neg_ratio=2, max_pos=1500, verbose=True):
        hist = []
        for ep in range(epochs):
            tot = 0.0
            for w in self.rng.permutation(len(windows)):
                win = windows[w]
                iu, ju = np.nonzero(np.triu(win.A_strong, 1))
                if len(iu) == 0:
                    continue
                if len(iu) > max_pos:
                    sel = self.rng.choice(len(iu), max_pos, replace=False)
                    iu, ju = iu[sel], ju[sel]
                n_neg = neg_ratio * len(iu)
                a = self.rng.integers(0, win.n, n_neg)
                b = self.rng.integers(0, win.n, n_neg)
                ok = a != b
                En, cache = self.forward(win.feats_z, mean_norm(win.A), train=True)
                loss, dEn = self._pair_loss(En, (iu, ju), (a[ok], b[ok]))
                self.opt.step(self.p, self.backward(dEn, cache))
                tot += loss
            hist.append(tot / len(windows))
            if verbose and (ep % 20 == 0 or ep == epochs - 1):
                print(f"    [GNN] epoch {ep + 1:3d}/{epochs}  loss={hist[-1]:.4f}")
        return hist

    def embed(self, win):
        return self.forward(win.feats_z, mean_norm(win.A), train=False)[0]


# --------------------------------------------------------------------------
class GAE:
    """Graph auto-encoder baseline: 2-layer GCN encoder, inner-product decoder."""

    def __init__(self, in_dim, hidden=32, out_dim=16, lr=0.01, wd=1e-4, seed=0):
        r = np.random.default_rng(seed)
        self.rng = r

        def glorot(a, b):
            lim = np.sqrt(6.0 / (a + b))
            return r.uniform(-lim, lim, (a, b))

        self.p = {"W1": glorot(in_dim, hidden), "W2": glorot(hidden, out_dim)}
        self.opt = Adam(self.p, lr=lr, wd=wd)

    def forward(self, X, An):
        U = An @ X
        Q = U @ self.p["W1"]
        H = np.maximum(Q, 0.0)
        M = H @ self.p["W2"]
        Z = An @ M
        return Z, (U, Q, H, An)

    def step(self, win):
        An = gcn_norm(win.A)
        Z, (U, Q, H, _) = self.forward(win.feats_z, An)
        n = win.n
        S = Z @ Z.T
        P = _sigmoid(S)
        T = np.minimum(win.A + np.eye(n), 1.0)
        pos_w = (n * n - T.sum()) / max(T.sum(), 1.0)
        wgt = np.where(T > 0, pos_w, 1.0)
        loss = np.mean(wgt * -(T * np.log(P + 1e-9) + (1 - T) * np.log(1 - P + 1e-9)))
        dS = wgt * (P - T) / (n * n)
        dZ = (dS + dS.T) @ Z
        dM = An.T @ dZ
        g = {"W2": H.T @ dM}
        dQ = (dM @ self.p["W2"].T) * (Q > 0)
        g["W1"] = U.T @ dQ
        self.opt.step(self.p, g)
        return loss

    def fit(self, windows, epochs=80, verbose=True):
        hist = []
        for ep in range(epochs):
            tot = sum(self.step(windows[w]) for w in self.rng.permutation(len(windows)))
            hist.append(tot / len(windows))
            if verbose and (ep % 20 == 0 or ep == epochs - 1):
                print(f"    [GAE] epoch {ep + 1:3d}/{epochs}  loss={hist[-1]:.4f}")
        return hist

    def embed(self, win):
        return self.forward(win.feats_z, gcn_norm(win.A))[0]

"""Sliding-window dynamic graph construction (paper Sec. 3.1, 3.2, 4.1).

For each 60 s window (30 s overlap) we build
  * feature matrix  X_v = [px, py, vx, vy, ax, ay, lane]   (window means, z-scored)
  * adjacency A     - edge (i,j) if the two vehicles are within 200 m in >= 50 %
                      of the snapshots of the window ("persistent" edges)
  * A_strong        - edges present in >= 90 % of snapshots (GNN positive pairs)
Only vehicles on the road during the *entire* window are clustered.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mobility import Trace

FEATURES = ["px", "py", "vx", "vy", "ax", "ay", "lane"]


@dataclass
class Window:
    index: int
    t_start: float
    t_end: float
    veh: np.ndarray          # indices into trace.ids
    feats: np.ndarray        # (n, 7) raw window means
    feats_z: np.ndarray      # (n, 7) z-scored per window
    frac: np.ndarray         # (n, n) fraction of snapshots with link
    A: np.ndarray            # (n, n) binary persistent adjacency
    A_strong: np.ndarray     # (n, n) binary strong adjacency
    snap_t: np.ndarray       # (S,) snapshot times
    snap_xy: np.ndarray      # (S, n, 2) coordinates at snapshots
    own_lo: float = 0.0      # time interval "owned" by this window (for T_conn)
    own_hi: float = 0.0

    @property
    def n(self) -> int:
        return len(self.veh)


def _zscore(F: np.ndarray) -> np.ndarray:
    mu = F.mean(0, keepdims=True)
    sd = F.std(0, keepdims=True)
    return (F - mu) / np.where(sd < 1e-9, 1.0, sd)


def build_windows(trace: Trace, cfg, min_vehicles: int | None = None, verbose=True):
    dt = trace.dt
    min_vehicles = min_vehicles or cfg.K * cfg.min_cluster_size
    t_first = trace.times[0] + cfg.warmup
    t_last = trace.times[-1]
    starts = np.arange(t_first, t_last - cfg.window + 1e-9, cfg.stride)
    snap_step = max(1, int(round(cfg.snapshot_every / dt)))
    windows, skipped = [], 0
    for s in starts:
        i0 = int(round((s - trace.times[0]) / dt))
        i1 = int(round((s + cfg.window - trace.times[0]) / dt))
        sl = slice(i0, i1 + 1)
        X, Y, L = trace.X[sl], trace.Y[sl], trace.lane[sl]
        present = ~np.isnan(X).any(0)
        if present.sum() < min_vehicles:
            skipped += 1
            continue
        veh = np.where(present)[0]
        X, Y, L = X[:, veh], Y[:, veh], L[:, veh]
        vx = np.gradient(X, dt, axis=0); vy = np.gradient(Y, dt, axis=0)
        ax = np.gradient(vx, dt, axis=0); ay = np.gradient(vy, dt, axis=0)
        feats = np.stack([X.mean(0), Y.mean(0), vx.mean(0), vy.mean(0),
                          ax.mean(0), ay.mean(0), np.rint(np.median(L, axis=0))], axis=1)
        snap = np.arange(0, X.shape[0], snap_step)
        xy = np.stack([X[snap], Y[snap]], axis=-1)                    # (S, n, 2)
        D = np.linalg.norm(xy[:, :, None, :] - xy[:, None, :, :], axis=-1)
        frac = (D <= cfg.comm_range).mean(0)
        np.fill_diagonal(frac, 0.0)
        A = (frac >= cfg.persist_edge).astype(float)
        A_strong = (frac >= cfg.persist_strong).astype(float)
        windows.append(Window(index=len(windows), t_start=float(s), t_end=float(s + cfg.window),
                              veh=veh, feats=feats, feats_z=_zscore(feats), frac=frac, A=A,
                              A_strong=A_strong, snap_t=s + snap * dt, snap_xy=xy))
    # time interval owned by each window: centred stride-long slice, first/last extended
    for k, w in enumerate(windows):
        c = w.t_start + cfg.window / 2
        w.own_lo, w.own_hi = c - cfg.stride / 2, c + cfg.stride / 2
        if k == 0:
            w.own_lo = w.t_start
        if k == len(windows) - 1:
            w.own_hi = w.t_end + 1e-9
    if verbose:
        n = np.array([w.n for w in windows])
        deg = np.mean([w.A.sum(1).mean() for w in windows])
        print(f"[windows] {len(windows)} windows ({skipped} skipped), vehicles/window "
              f"min={n.min()} mean={n.mean():.0f}; mean degree={deg:.1f}")
    if len(windows) < 3:
        raise RuntimeError("Fewer than 3 usable windows - check warmup/window settings and dataset length.")
    return windows

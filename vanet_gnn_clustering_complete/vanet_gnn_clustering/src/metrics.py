"""Temporal cluster-stability metrics (paper Sec. 5.2 / 5.3 / 6).

Clusters are re-labelled independently in every window, so label ids mean
nothing across windows. We therefore *track* clusters: consecutive windows are
matched with the Hungarian algorithm on the Jaccard overlap of member sets; a
pair is the "same cluster" if Jaccard >= cfg.match_jaccard. A chain of matched
clusters is one tracked cluster with a start window and an end window.

Definitions used here
  * cluster lifetime       : seconds a tracked chain exists (sum of the time
                             slices owned by its windows; max = observed time)
  * connectivity duration  : seconds of that lifetime during which all members
                             form ONE connected sub-graph (200 m links, checked
                             on 2 s snapshots), T_conn averaged over chains
  * vehicles leaving       : common vehicles of windows w-1 and w whose cluster
                             at w is not the continuation of their cluster at w-1
  * stability score        : 1 - mean fraction of vehicles leaving
  * silhouette             : on the shared z-scored feature space (same for all methods)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import silhouette_score


def _members(win, labels, K):
    return {c: set(win.veh[labels == c].tolist()) for c in range(K)}


def _jaccard_matrix(prev_m, cur_m):
    J = np.zeros((len(prev_m), len(cur_m)))
    for a, sa in prev_m.items():
        for b, sb in cur_m.items():
            u = len(sa | sb)
            J[a, b] = len(sa & sb) / u if u else 0.0
    return J


def _is_connected(xy, rng):
    n = len(xy)
    if n < 2:
        return n == 1
    D = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    ncomp, _ = connected_components(csr_matrix(D <= rng), directed=False)
    return ncomp == 1


def analyse_method(windows, labels, cfg):
    """Return (summary dict, per-window dict) for one clustering method."""
    K = cfg.K
    W = len(windows)
    min_sz = cfg.min_cluster_size
    # chain bookkeeping ------------------------------------------------------
    chain_of = []                    # per window: {cluster label -> chain id}
    chains = {}                      # chain id -> {"windows": [(w, label)]}
    nxt = 0
    leave_frac, n_clusters, sizes_all, retention = [], [], [], []
    for w in range(W):
        mem = _members(windows[w], labels[w], K)
        valid = {c for c, s in mem.items() if len(s) >= min_sz}
        n_clusters.append(len(valid))
        sizes_all.append([len(mem[c]) for c in sorted(valid)])
        cur_map = {}
        if w == 0:
            for c in valid:
                chains[nxt] = {"windows": [(w, c)]}
                cur_map[c] = nxt
                nxt += 1
        else:
            prev_mem = _members(windows[w - 1], labels[w - 1], K)
            J = _jaccard_matrix(prev_mem, mem)
            for a in range(K):
                if a not in chain_of[w - 1]:
                    J[a, :] = 0
            for b in range(K):
                if b not in valid:
                    J[:, b] = 0
            r, c_ = linear_sum_assignment(-J)
            for a, b in zip(r, c_):
                if J[a, b] >= cfg.match_jaccard and a in chain_of[w - 1] and b in valid:
                    cid = chain_of[w - 1][a]
                    chains[cid]["windows"].append((w, b))
                    cur_map[b] = cid
            for b in valid:
                if b not in cur_map:
                    chains[nxt] = {"windows": [(w, b)]}
                    cur_map[b] = nxt
                    nxt += 1
            # vehicles that stayed with their (tracked) cluster
            pv, cv = windows[w - 1].veh, windows[w].veh
            common, ip, ic = np.intersect1d(pv, cv, return_indices=True)
            stay = 0
            for k_, (p_i, c_i) in enumerate(zip(ip, ic)):
                a, b = labels[w - 1][p_i], labels[w][c_i]
                if a in chain_of[w - 1] and b in cur_map and chain_of[w - 1][a] == cur_map[b]:
                    stay += 1
            frac_leave = 1.0 - stay / max(len(common), 1)
            leave_frac.append(frac_leave)
            retention.append(len(common))
        chain_of.append(cur_map)

    # lifetime + connectivity duration per chain -----------------------------------
    own_len = np.array([max(win.own_hi - win.own_lo, 0.0) for win in windows])
    conn_cache = {}

    def conn_seconds(w, label):
        key = (w, label)
        if key not in conn_cache:
            win = windows[w]
            idx = np.where(labels[w] == label)[0]
            sel = np.where((win.snap_t >= win.own_lo) & (win.snap_t < win.own_hi))[0]
            if len(sel) == 0:
                conn_cache[key] = 0.0
            else:
                ok = [_is_connected(win.snap_xy[s][idx], cfg.comm_range) for s in sel]
                conn_cache[key] = float(np.mean(ok)) * own_len[w]
        return conn_cache[key]

    lifetimes, tconn = [], []
    for ch in chains.values():
        lifetimes.append(sum(own_len[w] for w, _ in ch["windows"]))
        tconn.append(sum(conn_seconds(w, c) for w, c in ch["windows"]))
    lifetimes, tconn = np.array(lifetimes), np.array(tconn)

    # silhouette on shared feature space ----------------------------------------------
    sil = []
    for w in range(W):
        lab = labels[w]
        if 2 <= len(np.unique(lab)) < len(lab):
            sil.append(silhouette_score(windows[w].feats_z, lab))
    sil = np.array(sil) if sil else np.array([np.nan])

    leave_frac = np.array(leave_frac)
    summary = {
        "stability_score": float(1 - leave_frac.mean()),
        "vehicles_leaving_pct_mean": float(100 * leave_frac.mean()),
        "vehicles_leaving_pct_median": float(100 * np.median(leave_frac)),
        "connectivity_duration_s": float(tconn.mean()),
        "connected_ratio": float(tconn.sum() / max(lifetimes.sum(), 1e-9)),
        "avg_cluster_lifetime_s": float(lifetimes.mean()),
        "max_cluster_lifetime_s": float(lifetimes.max()),
        "n_tracked_clusters": int(len(chains)),
        "silhouette": float(np.nanmean(sil)),
        "clusters_per_window_mean": float(np.mean(n_clusters)),
        "clusters_per_window_std": float(np.std(n_clusters)),
        "cluster_size_median": float(np.median(np.concatenate([np.array(s) for s in sizes_all]))),
        "cluster_size_iqr": float(np.subtract(*np.percentile(np.concatenate(
            [np.array(s) for s in sizes_all]), [75, 25]))),
    }
    chain_ids = [np.array([chain_of[w].get(int(l), -1) for l in labels[w]]) for w in range(W)]
    per_window = {"chain_ids": chain_ids, "leave_pct": 100 * leave_frac, "n_clusters": np.array(n_clusters),
                  "sizes": sizes_all, "lifetimes": lifetimes, "tconn": tconn,
                  "silhouette": sil}
    return summary, per_window

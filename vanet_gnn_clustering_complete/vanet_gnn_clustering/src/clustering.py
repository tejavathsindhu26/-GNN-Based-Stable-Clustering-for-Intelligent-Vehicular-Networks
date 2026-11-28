"""The four clustering approaches compared in the paper (Algorithm 1)."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.cluster import KMeans, SpectralClustering

METHODS = ["KMEANS", "SPECTRAL", "GAE", "GNN", "GNN-T"]


def _standardise(E):
    E = E - E.mean(0, keepdims=True)
    sd = E.std(0, keepdims=True)
    return E / np.where(sd < 1e-9, 1.0, sd)


def kmeans_labels(F, K, seed, n_init):
    return KMeans(n_clusters=K, n_init=n_init, random_state=seed).fit_predict(F)


def cluster_kmeans(win, cfg, seed):
    """Baseline: k-means on the raw (z-scored) vehicle feature vectors."""
    return kmeans_labels(win.feats_z, cfg.K, seed, 10)


def cluster_spectral(win, cfg, seed):
    """Baseline: spectral clustering on the (weighted) proximity graph."""
    aff = win.frac + 1e-4                        # tiny weight keeps graph connected
    np.fill_diagonal(aff, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SpectralClustering(n_clusters=cfg.K, affinity="precomputed",
                                  assign_labels="kmeans", random_state=seed).fit_predict(aff)


def cluster_gae(win, cfg, seed, model):
    """Baseline: GAE embeddings + k-means."""
    return kmeans_labels(_standardise(model.embed(win)), cfg.K, seed, 10)


def cluster_gnn(win, cfg, seed, model):
    """Proposed: GraphSAGE embeddings + multi-restart k-means (paper Sec. 2.3)."""
    return kmeans_labels(model.embed(win), cfg.K, seed, cfg.kmeans_restarts)


def cluster_gnn_temporal(win, cfg, seed, model, prev_win=None, prev_labels=None):
    """EXTENSION (not in the paper): GNN embeddings + temporally warm-started k-means.

    Centroids of window w start at the mean embedding (in window w) of the vehicles
    that belonged to each cluster in window w-1. Cluster ids therefore carry over
    and clusters only move when the data forces them to -> fewer vehicles leave.
    """
    E = model.embed(win)
    if prev_win is None:
        return kmeans_labels(E, cfg.K, seed, cfg.kmeans_restarts)
    common, ip, ic = np.intersect1d(prev_win.veh, win.veh, return_indices=True)
    init = np.zeros((cfg.K, E.shape[1]))
    fallback = KMeans(n_clusters=cfg.K, n_init=1, random_state=seed).fit(E).cluster_centers_
    for c in range(cfg.K):
        sel = ic[prev_labels[ip] == c]
        init[c] = E[sel].mean(0) if len(sel) >= cfg.min_cluster_size else fallback[c]
    return KMeans(n_clusters=cfg.K, init=init, n_init=1, random_state=seed).fit_predict(E)


def run_all(windows, cfg, gnn, gae, verbose=True):
    labels = {m: [] for m in METHODS}
    for k, w in enumerate(windows):
        s = cfg.seed + w.index
        prev_w = windows[k - 1] if k else None
        prev_l = labels["GNN-T"][k - 1] if k else None
        labels["GNN-T"].append(cluster_gnn_temporal(w, cfg, s, gnn, prev_w, prev_l))
        labels["KMEANS"].append(cluster_kmeans(w, cfg, s))
        labels["SPECTRAL"].append(cluster_spectral(w, cfg, s))
        labels["GAE"].append(cluster_gae(w, cfg, s, gae))
        labels["GNN"].append(cluster_gnn(w, cfg, s, gnn))
    if verbose:
        print(f"[cluster] clustered {len(windows)} windows with {', '.join(METHODS)}")
    return labels

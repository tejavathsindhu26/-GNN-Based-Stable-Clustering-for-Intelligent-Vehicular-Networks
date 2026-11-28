"""Central configuration. Defaults follow Section 4 of Nouri et al. (2026)."""
from dataclasses import dataclass


@dataclass
class Config:
    # ---- data -------------------------------------------------------------
    data_path: str = "data/mobility_synthetic.tcl"   # ns-2 mobility.tcl or CSV
    lane_mode: str = "y"          # "y": lane = round(y / lane_width) | "none"
    lane_width: float = 3.5
    sample_dt: float = 1.0        # trace resampling step (s)
    warmup: float = 60.0          # seconds discarded at start (paper: 60 s)

    # ---- graph / windows (paper: 200 m range, 60 s windows, 30 s overlap) ---
    comm_range: float = 200.0
    window: float = 60.0
    stride: float = 30.0
    snapshot_every: float = 2.0   # graph snapshot spacing inside a window (s)
    persist_edge: float = 0.5     # edge kept if present in >= 50 % of snapshots
    persist_strong: float = 0.9   # "strong" edges used as GNN positive pairs

    # ---- clustering ---------------------------------------------------------
    K: int = 6                    # desired number of clusters (same for all)
    min_cluster_size: int = 3     # smaller clusters count as dissolved
    match_jaccard: float = 0.3    # cluster-tracking threshold between windows
    kmeans_restarts: int = 20     # multi-restart k-means (paper Sec. 2.3)

    # ---- GNN / GAE ----------------------------------------------------------
    hidden: int = 32
    embed: int = 16
    epochs: int = 100
    temperature_scale: float = 2.0  # inverse temperature of cosine similarity in the GNN loss
    neg_ratio: int = 2             # negative pairs per positive pair
    lr: float = 0.01
    weight_decay: float = 1e-4    # L2 regularisation
    dropout: float = 0.2
    train_frac: float = 0.5       # first 50 % of windows used for training
    seed: int = 42

    # ---- cluster head selection ---------------------------------------------
    ch_w_persist: float = 0.35    # mean link persistence to cluster mates
    ch_w_reach: float = 0.15      # share of mates reachable in 1 hop
    ch_w_central: float = 0.25    # closeness to the cluster centroid
    ch_w_speed: float = 0.25      # similarity to the cluster's mean speed
    ch_margin: float = 0.15       # hysteresis: challenger must beat incumbent by this score
    ch_min_reach: float = 0.3     # incumbent is replaced if it reaches fewer mates than this

    # ---- output -------------------------------------------------------------
    out_dir: str = "results"

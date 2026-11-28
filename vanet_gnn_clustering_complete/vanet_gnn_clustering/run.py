#!/usr/bin/env python3
"""End-to-end pipeline: mobility trace -> dynamic graphs -> GNN/baselines -> stability metrics.

Examples
  python run.py                                  # synthetic highway trace (auto-generated)
  python run.py --data data/mobility.tcl         # real ns-2 mobility file (e.g. VANETS dataset)
  python run.py --data trace.csv --warmup 0      # CSV: time,id,x,y[,lane]
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from config import Config
from src.cluster_head import STRATEGIES, evaluate_cluster_heads, select_cluster_heads
from src.clustering import METHODS, run_all
from src.graph_stats import graph_statistics
from src.metrics import analyse_method
from src.mobility import generate_synthetic_tcl, load_trace
from src.nn import GAE, GraphSAGE
from src.plots import make_all, make_ch_plots, make_graph_plot
from src.windows import build_windows


def parse_args():
    c = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=c.data_path)
    p.add_argument("--out", default=c.out_dir)
    p.add_argument("--K", type=int, default=c.K, help="number of clusters")
    p.add_argument("--epochs", type=int, default=c.epochs)
    p.add_argument("--warmup", type=float, default=c.warmup, help="seconds to skip at the start of the trace")
    p.add_argument("--range", type=float, default=c.comm_range, dest="comm_range", help="communication range (m)")
    p.add_argument("--window", type=float, default=c.window)
    p.add_argument("--stride", type=float, default=c.stride)
    p.add_argument("--lane-mode", default=c.lane_mode, choices=["y", "none"])
    p.add_argument("--train-frac", type=float, default=c.train_frac)
    p.add_argument("--seed", type=int, default=c.seed)
    p.add_argument("--runs", type=int, default=1, help="repeat training with different seeds and report mean/std")
    p.add_argument("--regenerate", action="store_true", help="regenerate the synthetic trace")
    return p.parse_args()


def run_once(cfg, windows, verbose=True, return_models=False):
    """Train both models, cluster all windows with all methods, compute metrics."""
    n_train = max(1, int(round(cfg.train_frac * len(windows))))
    train_w = windows[:n_train]
    d = windows[0].feats_z.shape[1]
    if verbose:
        print("[train] GraphSAGE (proposed)")
    gnn = GraphSAGE(d, cfg.hidden, cfg.embed, cfg.lr, cfg.weight_decay, cfg.dropout, cfg.seed,
                    cfg.temperature_scale)
    h_gnn = gnn.fit(train_w, cfg.epochs, neg_ratio=cfg.neg_ratio, verbose=verbose)
    if verbose:
        print("[train] GAE (baseline)")
    gae = GAE(d, cfg.hidden, cfg.embed, cfg.lr, cfg.weight_decay, cfg.seed)
    h_gae = gae.fit(train_w, cfg.epochs, verbose=verbose)
    labels = run_all(windows, cfg, gnn, gae, verbose=verbose)
    summary, per = {}, {}
    for m in METHODS:
        summary[m], per[m] = analyse_method(windows, labels[m], cfg)
    if return_models:
        return summary, per, {"GraphSAGE": h_gnn, "GAE": h_gae}, (gnn, gae)
    return summary, per, {"GraphSAGE": h_gnn, "GAE": h_gae}


def evaluate_all_ch(cfg, windows, per):
    """CH metrics for every clustering method x CH strategy; also returns the Proposed CHs."""
    rows, proposed = [], {}
    for m in METHODS:
        for st in STRATEGIES:
            chs = select_cluster_heads(windows, per[m]["chain_ids"], cfg, st, seed=cfg.seed)
            rows.append({"method": m, "strategy": st, **evaluate_cluster_heads(windows, per[m]["chain_ids"], chs, cfg)})
            if st == "Proposed":
                proposed[m] = chs
    return rows, proposed


COLS = ["stability_score", "vehicles_leaving_pct_mean", "connectivity_duration_s", "connected_ratio",
        "avg_cluster_lifetime_s", "silhouette", "clusters_per_window_mean", "clusters_per_window_std",
        "cluster_size_median", "cluster_size_iqr", "n_tracked_clusters", "max_cluster_lifetime_s",
        "vehicles_leaving_pct_median"]
SHOW = {"stability_score": "Stability", "vehicles_leaving_pct_mean": "Leaving %",
        "connectivity_duration_s": "T_conn (s)", "connected_ratio": "Conn.ratio",
        "avg_cluster_lifetime_s": "Lifetime (s)", "silhouette": "Silhouette"}


def main():
    a = parse_args()
    cfg = Config(data_path=a.data, out_dir=a.out, K=a.K, epochs=a.epochs, warmup=a.warmup,
                 comm_range=a.comm_range, window=a.window, stride=a.stride, lane_mode=a.lane_mode,
                 train_frac=a.train_frac, seed=a.seed)
    np.random.seed(cfg.seed)
    t0 = time.time()

    # 1. mobility data ------------------------------------------------------------
    if (not os.path.exists(cfg.data_path)) or a.regenerate:
        if cfg.data_path != Config().data_path:
            raise SystemExit(f"Dataset not found: {cfg.data_path}")
        print(f"[data] generating synthetic highway trace -> {cfg.data_path}")
        os.makedirs(os.path.dirname(cfg.data_path) or ".", exist_ok=True)
        generate_synthetic_tcl(cfg.data_path, seed=cfg.seed)
    trace = load_trace(cfg.data_path, cfg.sample_dt, cfg.lane_mode, cfg.lane_width)
    print(f"[data] {cfg.data_path}: {trace.describe()}")

    # 2. dynamic graphs -------------------------------------------------------------
    windows = build_windows(trace, cfg)
    n_train = max(1, int(round(cfg.train_frac * len(windows))))
    print(f"[split] training on the first {n_train} windows, clustering all {len(windows)} windows")

    # 3-5. train, cluster, measure (run 0 = detailed, extra runs = different seeds) ------------
    summary, per, hist = run_once(cfg, windows)
    all_runs = [summary]
    for r in range(1, a.runs):
        cfg_r = Config(**{**cfg.__dict__, "seed": cfg.seed + 1000 * r})
        print(f"\n[run {r + 1}/{a.runs}] seed={cfg_r.seed}")
        s_r, _, _ = run_once(cfg_r, windows, verbose=False)
        all_runs.append(s_r)

    os.makedirs(cfg.out_dir, exist_ok=True)
    df = pd.DataFrame(summary).T[COLS]
    df.round(4).to_csv(os.path.join(cfg.out_dir, "summary_metrics.csv"))
    pw = pd.DataFrame({f"{m}_leave_pct": per[m]["leave_pct"] for m in METHODS})
    pw.index.name = "window_transition"
    pw.round(3).to_csv(os.path.join(cfg.out_dir, "vehicles_leaving_per_window.csv"))
    with open(os.path.join(cfg.out_dir, "run_info.json"), "w") as fh:
        json.dump({"data": cfg.data_path, "trace": trace.describe(), "n_windows": len(windows),
                   "n_train_windows": n_train, "K": cfg.K, "seed": cfg.seed, "runs": a.runs,
                   "runtime_s": round(time.time() - t0, 1)}, fh, indent=2)
    make_all(summary, per, os.path.join(cfg.out_dir, "figures"), hist)

    # 5b. graph statistics + cluster-head selection --------------------------------------------------
    gs = graph_statistics(windows)
    gs.round(3).to_csv(os.path.join(cfg.out_dir, "graph_statistics.csv"), index=False)
    ch_rows, _ = evaluate_all_ch(cfg, windows, per)
    chdf = pd.DataFrame(ch_rows)
    chdf.round(3).to_csv(os.path.join(cfg.out_dir, "cluster_head_metrics.csv"), index=False)
    make_ch_plots(chdf, os.path.join(cfg.out_dir, "figures"))
    make_graph_plot(gs, os.path.join(cfg.out_dir, "figures"))

    # 6. report ----------------------------------------------------------------------------------------
    print("\n" + "=" * 78 + f"\nRESULTS  (higher is better, except Leaving %)   run 1 / seed {cfg.seed}\n" + "=" * 78)
    show = df[list(SHOW)].rename(columns=SHOW)
    print(show.round(3).to_string())
    if a.runs > 1:
        stack = np.stack([pd.DataFrame(r).T[list(SHOW)].to_numpy(float) for r in all_runs])
        mean, std = stack.mean(0), stack.std(0)
        ms = pd.DataFrame(index=METHODS, columns=list(SHOW.values()), dtype=object)
        for i in range(len(METHODS)):
            for j, c in enumerate(SHOW.values()):
                ms.iloc[i, j] = f"{mean[i, j]:.3f} +/- {std[i, j]:.3f}"
        ms.to_csv(os.path.join(cfg.out_dir, "summary_mean_std.csv"))
        print("\n" + "-" * 78 + f"\nMEAN +/- STD over {a.runs} training seeds (same trace)\n" + "-" * 78)
        print(ms.to_string())
    print("\n" + "-" * 78 + "\nCLUSTER-HEAD SELECTION on GNN-T clusters (Proposed = score + hysteresis)\n" + "-" * 78)
    print(chdf[chdf.method == "GNN-T"].drop(columns="method").set_index("strategy").round(1).rename(columns={
        "ch_change_rate_pct": "CH change %", "ch_tenure_s": "Tenure s", "ch_coverage_pct": "1-hop cov %",
        "ch_reach_pct": "Reach % (PDR proxy)", "control_msgs_per_window": "Ctrl msgs/win"}).to_string())
    print(f"Graph: mean degree {gs.avg_degree.mean():.1f}, largest component {gs.largest_cc_pct.mean():.1f} %")
    print("=" * 78)
    print("GNN   = paper-faithful (independent multi-restart k-means per window)")
    print("GNN-T = extension: temporally warm-started k-means on the same GNN embeddings")
    print(f"Saved: {cfg.out_dir}/summary_metrics.csv, vehicles_leaving_per_window.csv, figures/*.png")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

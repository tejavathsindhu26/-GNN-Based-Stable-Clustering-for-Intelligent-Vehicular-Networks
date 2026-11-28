#!/usr/bin/env python3
"""Build the interactive map dashboard (one self-contained HTML file).

    python export_dashboard.py                              # synthetic trace
    python export_dashboard.py --data data/mobility.tcl --warmup 0   # your real dataset

Then double-click  results/dashboard.html  (needs internet in the browser for map tiles).
It runs the whole pipeline (windows -> GNN/baselines -> tracked clusters) and embeds the
vehicle positions, tracked cluster ids and metrics into dashboard/template.html.
"""
import argparse
import json
import os

import numpy as np

from config import Config
from run import METHODS, evaluate_all_ch, run_once
from src.mobility import generate_synthetic_tcl, load_trace
from src.windows import build_windows


def main():
    c = Config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=c.data_path)
    p.add_argument("--out", default="results/dashboard.html")
    p.add_argument("--K", type=int, default=c.K)
    p.add_argument("--epochs", type=int, default=c.epochs)
    p.add_argument("--warmup", type=float, default=c.warmup)
    p.add_argument("--range", type=float, default=c.comm_range, dest="comm_range")
    p.add_argument("--window", type=float, default=c.window)
    p.add_argument("--stride", type=float, default=c.stride)
    p.add_argument("--lane-mode", default=c.lane_mode, choices=["y", "none"])
    p.add_argument("--seed", type=int, default=c.seed)
    a = p.parse_args()
    cfg = Config(data_path=a.data, K=a.K, epochs=a.epochs, warmup=a.warmup, comm_range=a.comm_range,
                 window=a.window, stride=a.stride, lane_mode=a.lane_mode, seed=a.seed)

    if not os.path.exists(cfg.data_path):
        if cfg.data_path != Config().data_path:
            raise SystemExit(f"Dataset not found: {cfg.data_path}")
        os.makedirs(os.path.dirname(cfg.data_path) or ".", exist_ok=True)
        generate_synthetic_tcl(cfg.data_path, seed=cfg.seed)
    trace = load_trace(cfg.data_path, cfg.sample_dt, cfg.lane_mode, cfg.lane_width)
    print(f"[data] {trace.describe()}")
    windows = build_windows(trace, cfg)
    summary, per, _, (gnn, gae) = run_once(cfg, windows, verbose=False, return_models=True)
    ch_rows, ch_prop = evaluate_all_ch(cfg, windows, per)
    print("[cluster] done; writing dashboard ...")

    # keep only vehicles that appear in some window; remap column indices
    used = np.unique(np.concatenate([w.veh for w in windows]))
    remap = {int(g): k for k, g in enumerate(used)}
    f0 = int(round((windows[0].t_start - trace.times[0]) / trace.dt))
    f1 = int(round((windows[-1].t_end - trace.times[0]) / trace.dt)) + 1
    X = trace.X[f0:f1][:, used]
    Y = trace.Y[f0:f1][:, used]

    def rows(A):
        return [[None if np.isnan(v) else round(float(v), 1) for v in r] for r in A]

    data = {
        "meta": {"dt": trace.dt, "t0": float(trace.times[f0]), "methods": METHODS, "range": cfg.comm_range,
                 "K": cfg.K, "source": os.path.basename(cfg.data_path), "n_vehicles": int(len(used)),
                 "n_windows": len(windows), "n_train": max(1, int(round(cfg.train_frac * len(windows))))},
        "X": rows(X), "Y": rows(Y),
        "windows": [{"lo": w.own_lo, "hi": w.own_hi, "veh": [remap[int(v)] for v in w.veh],
                     "chain": {m: [int(c) for c in per[m]["chain_ids"][k]] for m in METHODS},
                     "ch": {m: {str(cid): remap[int(w.veh[loc])] for cid, loc in ch_prop[m][k].items()} for m in METHODS}}
                    for k, w in enumerate(windows)],
        "summary": {m: {k: round(float(summary[m][k]), 4) for k in
                        ["stability_score", "vehicles_leaving_pct_mean", "connectivity_duration_s",
                         "avg_cluster_lifetime_s", "connected_ratio"]} for m in METHODS},
        "models": {
            "gnn": {k: np.round(v, 5).tolist() for k, v in gnn.p.items()},
            "gae": {k: np.round(v, 5).tolist() for k, v in gae.p.items()},
        },
        "chmetrics": {m: {r["strategy"]: {k: round(float(r[k]), 2) for k in
                                           ["ch_change_rate_pct", "ch_tenure_s", "ch_coverage_pct", "ch_reach_pct", "control_msgs_per_window"]}
                          for r in ch_rows if r["method"] == m} for m in METHODS},
        "leave": {m: [round(float(v), 2) for v in per[m]["leave_pct"]] for m in METHODS},
    }
    tpl = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard", "template.html")
    html = open(tpl, encoding="utf-8").read().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"[done] {a.out}  ({os.path.getsize(a.out) / 1e6:.1f} MB)  -> open it in Chrome / Edge")


if __name__ == "__main__":
    main()

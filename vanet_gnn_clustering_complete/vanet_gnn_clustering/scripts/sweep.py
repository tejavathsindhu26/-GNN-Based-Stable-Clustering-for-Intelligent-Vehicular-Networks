#!/usr/bin/env python3
"""Stage 6 - performance evaluation over many traffic scenarios (vehicle count x speed).

    python scripts/sweep.py                       # 3 vehicle counts x 3 speeds (about 2-4 minutes)
    python scripts/sweep.py --vehicles 60 150 300 --speeds 50 90 130 --epochs 60

For every scenario a new synthetic highway trace is generated, all five clustering methods are run and the
stability / connectivity / cluster-head metrics are collected into results/sweep_results.csv + a figure.
"""
import argparse
import dataclasses
import os
import sys
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from run import METHODS, evaluate_all_ch, run_once
from src.mobility import generate_synthetic_tcl, load_trace
from src.windows import build_windows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vehicles", type=int, nargs="+", default=[60, 150, 250])
    ap.add_argument("--speeds", type=float, nargs="+", default=[60, 90, 120], help="km/h")
    ap.add_argument("--duration", type=float, default=480)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    rows = []
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for n in a.vehicles:
            for v in a.speeds:
                path = os.path.join(tmp, f"m_{n}_{int(v)}.tcl")
                generate_synthetic_tcl(path, n_vehicles=n, road_len=n * 33.3, duration=a.duration, seed=a.seed,
                                       v_mean=v / 3.6, spread=14 / 3.6)
                cfg = Config(data_path=path, epochs=a.epochs, seed=a.seed)
                windows = build_windows(load_trace(path), cfg, verbose=False)
                summary, per, _ = run_once(cfg, windows, verbose=False)
                ch_rows, _ = evaluate_all_ch(cfg, windows, per)
                chd = {(r["method"], r["strategy"]): r for r in ch_rows}
                for m in METHODS:
                    c = chd[(m, "Proposed")]
                    rows.append({"vehicles": n, "speed_kmh": v, "method": m, **{k: summary[m][k] for k in
                                 ["stability_score", "vehicles_leaving_pct_mean", "connectivity_duration_s", "connected_ratio", "avg_cluster_lifetime_s"]},
                                 "ch_change_rate_pct": c["ch_change_rate_pct"], "ch_tenure_s": c["ch_tenure_s"],
                                 "ch_coverage_pct": c["ch_coverage_pct"], "ch_reach_pct": c["ch_reach_pct"]})
                print(f"  n={n:4d} v={v:5.0f} km/h  GNN-T stability={summary['GNN-T']['stability_score']:.3f} "
                      f"conn={summary['GNN-T']['connected_ratio']:.2f}   [{time.time() - t0:.0f}s]")
    df = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    df.round(4).to_csv(os.path.join(a.out, "sweep_results.csv"), index=False)
    col = {"KMEANS": "#a6a6a6", "SPECTRAL": "#4fd1c5", "GAE": "#63b3ed", "GNN": "#f6ad55", "GNN-T": "#c00000"}
    fig, axs = plt.subplots(2, len(a.speeds), figsize=(4.4 * len(a.speeds), 7), squeeze=False)
    for j, v in enumerate(a.speeds):
        for i, (k, t) in enumerate([("stability_score", "Stability"), ("connected_ratio", "Connected ratio")]):
            ax = axs[i][j]
            for m in METHODS:
                d = df[(df.method == m) & (df.speed_kmh == v)].sort_values("vehicles")
                ax.plot(d.vehicles, d[k], "-o", color=col[m], label=m, lw=2.5 if m == "GNN-T" else 1.5)
            ax.set_title(f"{t} at {v:.0f} km/h", fontweight="bold"); ax.set_xlabel("Vehicles"); ax.grid(alpha=.3); ax.set_ylim(0, 1.02)
    axs[0][0].legend(fontsize=8)
    fig.tight_layout(); os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    fig.savefig(os.path.join(a.out, "figures", "fig23_scenario_sweep.png"), dpi=140); plt.close(fig)
    print(f"Saved {a.out}/sweep_results.csv and figures/fig23_scenario_sweep.png  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

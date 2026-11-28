"""Figures mirroring the paper's result plots (Figs. 10-19)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"KMEANS": "#ff8a8a", "SPECTRAL": "#72d6d0", "GAE": "#6cc5dc", "GNN": "#a9d6c2", "GNN-T": "#f2c46d"}
LINE = {"KMEANS": "tab:blue", "SPECTRAL": "tab:orange", "GAE": "tab:green", "GNN": "tab:red", "GNN-T": "tab:purple"}


def _bar(ax, methods, vals, ylabel, title, fmt="{:.0f}"):
    b = ax.bar(methods, vals, color=[COL[m] for m in methods])
    for r, v in zip(b, vals):
        ax.text(r.get_x() + r.get_width() / 2, r.get_height(), fmt.format(v),
                ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_ylabel(ylabel); ax.set_title(title, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.15 + 1e-9)


def make_all(summary, per, out_dir, training_hist=None):
    os.makedirs(out_dir, exist_ok=True)
    M = list(summary)

    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, name), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    _bar(ax, M, [summary[m]["connectivity_duration_s"] for m in M], "Seconds", "Cluster Connectivity Duration (T_conn)")
    save(fig, "fig10_connectivity_duration.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in M:
        y = per[m]["leave_pct"]
        ax.plot(np.arange(1, len(y) + 1), y, "-o", ms=4, color=LINE[m], label=m)
    ax.set_xlabel("Time window transition"); ax.set_ylabel("Vehicles leaving cluster (%)")
    ax.set_title("Vehicles Leaving Clusters Over Time", fontweight="bold"); ax.legend(); ax.grid(alpha=.3)
    save(fig, "fig11_vehicles_leaving_over_time.png")

    fig, ax = plt.subplots(figsize=(6, 4))
    _bar(ax, M, [summary[m]["avg_cluster_lifetime_s"] for m in M], "Seconds", "Average Cluster Lifetime")
    save(fig, "fig12_cluster_lifetime.png")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot([np.concatenate([np.array(s) for s in per[m]["sizes"]]) for m in M], tick_labels=M)
    ax.set_ylabel("Vehicles per cluster"); ax.set_title("Cluster Size Distribution", fontweight="bold")
    save(fig, "fig13_cluster_size.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    w = 0.16
    metrics = [("Stability", "stability_score"), ("Connected ratio", "connected_ratio"), ("Silhouette", "silhouette")]
    for k, m in enumerate(M):
        ax.bar(np.arange(len(metrics)) + (k - 2) * w, [summary[m][key] for _, key in metrics], w,
               label=m, color=LINE[m])
    ax.set_xticks(range(len(metrics))); ax.set_xticklabels([n for n, _ in metrics])
    ax.set_ylim(0, 1.05); ax.set_title("Multi-Metric Comparison", fontweight="bold"); ax.legend(); ax.set_ylabel("Score")
    save(fig, "fig14_multi_metric.png")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.boxplot([per[m]["leave_pct"] for m in M], tick_labels=M)
    ax.set_ylabel("Percentage (%)"); ax.set_title("Percentage of Vehicles Leaving Clusters", fontweight="bold")
    save(fig, "fig15_leaving_boxplot.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = max(per[m]["lifetimes"].max() for m in M)
    bins = np.linspace(0, top, 25)
    for m in M:
        ax.hist(per[m]["lifetimes"], bins=bins, alpha=.6, color=COL[m], label=m)
    ax.set_xlabel("Cluster lifetime (s)"); ax.set_ylabel("Frequency")
    ax.set_title("Cluster Lifetime Distribution", fontweight="bold"); ax.legend()
    save(fig, "fig16_lifetime_distribution.png")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in M:
        y = per[m]["n_clusters"]
        ax.plot(np.arange(len(y)), y, "-^", ms=4, color=LINE[m], label=m)
    ax.set_xlabel("Time window"); ax.set_ylabel("Clusters (>= 3 vehicles)")
    ax.set_title("Number of Identified Clusters Over Time", fontweight="bold"); ax.legend(); ax.grid(alpha=.3)
    save(fig, "fig17_clusters_over_time.png")

    fig, axs = plt.subplots(1, 2, figsize=(9, 4))
    _bar(axs[0], M, [summary[m]["silhouette"] for m in M], "Silhouette", "Silhouette Score", "{:.2f}")
    _bar(axs[1], M, [summary[m]["stability_score"] for m in M], "Stability", "Cluster Stability Over Time", "{:.2f}")
    axs[0].set_ylim(0, 1); axs[1].set_ylim(0, 1)
    save(fig, "fig18_19_silhouette_stability.png")

    if training_hist:
        fig, ax = plt.subplots(figsize=(6, 4))
        for name, h in training_hist.items():
            ax.plot(h, label=name)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.set_title("Training loss", fontweight="bold"); ax.legend()
        save(fig, "training_loss.png")


def make_ch_plots(df, out_dir):
    """Cluster-head figures: strategies on GNN-T clusters, and Proposed CH across clustering methods."""
    os.makedirs(out_dir, exist_ok=True)
    cols = [("ch_change_rate_pct", "CH change rate (%)", "lower is better"), ("ch_tenure_s", "CH tenure (s)", "higher is better"),
            ("ch_coverage_pct", "1-hop coverage (%)", "higher is better"), ("ch_reach_pct", "Reachability / PDR proxy (%)", "higher is better")]
    scol = {"Random": "#bdbdbd", "Lowest-ID": "#8c8c8c", "Weighted": "#e58a8a", "Proposed": "#c00000"}
    d = df[df.method == "GNN-T"].set_index("strategy")
    fig, axs = plt.subplots(1, 4, figsize=(15, 4))
    for ax, (k, t, sub) in zip(axs, cols):
        vals = [d.loc[s_, k] for s_ in scol]
        b = ax.bar(list(scol), vals, color=list(scol.values()))
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{v:.0f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
        ax.set_title(t + "\n(" + sub + ")", fontsize=10, fontweight="bold"); ax.tick_params(axis="x", labelsize=8)
        ax.set_ylim(0, max(vals) * 1.18 + 1e-9)
    fig.suptitle("Cluster-head selection strategies on GNN-T clusters", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig20_ch_strategies.png"), dpi=140); plt.close(fig)
    p = df[df.strategy == "Proposed"].set_index("method")
    ms = list(p.index)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (k, t) in zip(axs, [("ch_tenure_s", "CH tenure (s)"), ("ch_coverage_pct", "1-hop coverage (%)"), ("ch_reach_pct", "Reachability / PDR proxy (%)")]):
        vals = [p.loc[m, k] for m in ms]
        b = ax.bar(ms, vals, color=[COL.get(m, "#999") for m in ms])
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{v:.0f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
        ax.set_title(t, fontweight="bold"); ax.set_ylim(0, max(vals) * 1.18 + 1e-9)
    fig.suptitle("Proposed cluster-head selection on each clustering method", fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig21_ch_by_method.png"), dpi=140); plt.close(fig)


def make_graph_plot(gs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    axs[0].plot(gs.window, gs.avg_degree, "-o", ms=3, color="tab:red"); axs[0].set_title("Average degree", fontweight="bold")
    axs[1].plot(gs.window, gs.largest_cc_pct, "-o", ms=3, color="tab:blue"); axs[1].set_title("Largest component (%)", fontweight="bold")
    axs[2].plot(gs.window, gs.components, "-o", ms=3, color="tab:green"); axs[2].set_title("Connected components", fontweight="bold")
    for a in axs:
        a.set_xlabel("Window"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "fig22_graph_statistics.png"), dpi=140); plt.close(fig)

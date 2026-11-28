# GNN-Based Stable Clustering for Intelligent Vehicular Networks - Project Documentation

Team: T. Sindhu (B23DS062), S. Akshar (B23DS025), K. Rohan Adithya (B23DS008), B. Sravitha (B23DS064)   Supervisor: V. Prashanthi
Base paper: H. Nouri et al., "Improving clustering stability in intelligent vehicular networks using Graph Neural Networks", Discover Networks 2:8, 2026.

## Chapter 1 - Introduction
**Background.** In Intelligent Vehicular Networks (IVNs) vehicles talk to each other (V2V) and to roadside units (V2I). Grouping vehicles into clusters, each with a cluster head (CH), reduces signalling and supports cooperative driving. On highways the vehicles move fast, links break, and clusters fall apart.
**Problem.** Classic clustering (k-means, spectral, auto-encoders) forms short-lived or disconnected clusters; frequent re-clustering and CH changes cost control messages.
**Objectives.** (1) build dynamic V2V graphs from mobility traces; (2) learn vehicle embeddings with GraphSAGE; (3) form stable, connected clusters; (4) select a stable cluster head per cluster; (5) evaluate against K-means, spectral clustering and GAE; (6) provide an interactive dashboard.
**Scope.** Highway traffic, 200 m radio range, 60 s windows. Evaluated on simulated traffic; delivery ratio and overhead are proxies.

## Chapter 2 - Literature Survey
- **Distributed / cluster-head based (MANET heritage):** DSRC-based election using position, speed, direction (Maslekar 2011, Bali 2014, Cooper 2017). Problem: communication overhead in dense, dynamic traffic.
- **Machine-learning clustering:** k-means and variants, fuzzy logic, spectral clustering (Kandali 2023; Khudhair 2023). Problem: do not capture topology and temporal change.
- **GNN-based:** Hu & Lee 2022 (GNN clustering, sensitive to structural noise), Graham 2023 (edge clustering, scalability), Shandilya 2025 (VAST-GCN, memory cost), GNN+DRL 2024 (policies easy to manipulate).
- **Research gap (from the base paper):** sensitivity to noise, memory and compute cost, and no temporal-stability metrics. The base paper adds GraphSAGE clustering and metrics for temporal stability (connectivity duration, cluster lifetime); this project re-implements it, adds a temporal warm start (GNN-T), cluster head selection and a dashboard.

## Chapter 3 - Methodology
1. **Dataset collection & preprocessing** (`scripts/collect_dataset.py`, `src/mobility.py`, `src/preprocess.py`): ns-2 `mobility.tcl` or CSV -> position per second; remove NaN rows, duplicates, impossible speed jumps, short trajectories; validation report.
2. **Graph construction** (`src/windows.py`, `src/graph_stats.py`): 60 s windows, 30 s stride; vehicles present for the whole window; features X = [px, py, vx, vy, ax, ay, lane] (z-scored); edge if within 200 m in at least 50 % of 2 s snapshots (strong edge: 90 %).
3. **GNN model** (`src/nn.py`): 2 GraphSAGE layers, h_N(v) = mean of neighbours, h_v = ReLU(W [h_v || h_N(v)]); 7 -> 32 -> 16, L2-normalised embedding; unsupervised loss on strong edges vs random pairs; Adam lr 0.01, dropout 0.2, L2 1e-4, 100 epochs; trained on the first 50 % of windows, applied to all (inductive).
4. **Stable cluster formation** (`src/clustering.py`, `src/metrics.py`): K = 6; k-means on embeddings (GNN) or warm-started from the previous window (GNN-T); clusters are tracked across windows by Hungarian matching on Jaccard overlap (>= 0.3).
5. **Cluster head selection** (`src/cluster_head.py`): score = 0.35 link persistence + 0.15 reach + 0.25 centrality + 0.25 speed similarity; hysteresis margin 0.15; incumbent replaced if it reaches fewer than 30 % of members. Baselines: Random, Lowest-ID, Weighted (no memory).
6. **Metrics:** stability, vehicles leaving, T_conn, lifetime, connected ratio, silhouette; CH change rate, tenure, 1-hop coverage, reachability (PDR proxy), control messages (overhead proxy).
7. **UI** (`dashboard/template.html`): browser dashboard (Leaflet) with live simulation of 20-400 vehicles at 20-160 km/h, five methods, cluster heads and tables.

## Chapter 4 - Results and Analysis
**Dataset:** 144,145 records, 150 vehicles, 0-960 s, 0 rows removed. **Graphs:** 29 windows, mean degree 10.1, largest component 74 %, density 0.07.

| Method | Stability | Leaving % | T_conn (s) | Connected ratio | Lifetime (s) |
|---|---|---|---|---|---|
| KMEANS | 0.959 | 4.148 | 51.274 | 0.087 | 588.468 |
| SPECTRAL | 0.965 | 3.533 | 489.444 | 0.816 | 600.000 |
| GAE | 0.770 | 23.018 | 116.748 | 0.468 | 249.538 |
| GNN | 0.908 | 9.190 | 328.846 | 0.618 | 529.154 |
| GNN-T | 0.965 | 3.499 | 628.883 | 0.735 | 855.000 |

(mean of 5 training seeds, simulated 150-vehicle highway)

**Analysis.** K-means is stable but 91 % of its cluster time is disconnected. Spectral clustering is the strongest baseline. GAE is least stable. The paper's GNN improves on GAE (0.908 vs 0.770). GNN-T equals spectral clustering on stability (0.965) and has the longest connectivity (629 s) and lifetime (855 s).

**Cluster heads (GNN-T clusters).** Proposed: change rate 13.1 %, tenure 193 s, 1-hop coverage 52.6 %, reach 85.7 %, 22.8 control messages per window; Lowest-ID changes 21 % and covers 34 %; Weighted changes 32 %; Random changes 95 %.

**Scenario sweep** (`scripts/sweep.py`, 9 scenarios): GNN-T stability 0.86-0.98; at least as stable as the paper's GNN and better than GAE in 9 of 9; longest T_conn in 4 of 9.

**Limitations.** Simulated traffic; the paper's 99.4 % accuracy is not reproducible (no ground-truth labels; no confusion matrix is defined); PDR/overhead are proxies; GNN weights trained on 150 vehicles are weaker at 400 vehicles and 130 km/h (GNN 0.77, GNN-T 0.91 in the dashboard test).

**Conclusion and future work.** The pipeline from dataset to dashboard is implemented and tested (11 unit tests, 17 UI tests). Future work: run on the real I-880 trace, NS-3 PDR and overhead, temporal attention, robustness to GPS noise and packet loss.

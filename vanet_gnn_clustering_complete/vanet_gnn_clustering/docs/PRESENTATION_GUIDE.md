# Presentation Guide - figures, files, methods and viva answers

All numbers: simulated 150-vehicle highway, mean of 5 training seeds (cluster-head table: seed 42, GNN-T clusters).

## 1. The five methods and their role (say this first)

The methods are a ladder: each one adds ONE new idea, so the comparison shows what each idea is worth.

| Method | Role in the project | How it clusters | Weakness / what the result shows | Code |
|---|---|---|---|---|
| **K-means** | Baseline 1: features only | k-means on [position, speed, acceleration, lane], no links | Stable (0.959) but clusters are connected only 9 % of the time: similar vehicles are not always within radio range | `cluster_kmeans` in `src/clustering.py` |
| **Spectral** | Baseline 2: graph only, no learning | spectral clustering of the 200 m link graph (edge weight = link persistence) | Strong baseline: stability 0.965, connected ratio 0.82; but ignores speed/lane and needs an eigen-decomposition (slow for big N) | `cluster_spectral` |
| **GAE** | Baseline 3: learned graph embedding | GCN auto-encoder reconstructs the adjacency matrix, then k-means on the embedding | Learns structure but not stability: least stable (0.770, 23 % vehicles switch per window) | `GAE` class in `src/nn.py`, `cluster_gae` |
| **GNN (GraphSAGE, base paper)** | The paper's method | 2-layer GraphSAGE embedding trained to pull vehicles with persistent links together, then multi-restart k-means in every window | Better than GAE (0.908) and better connectivity than K-means, but each window is clustered independently, so cluster ids jump | `GraphSAGE` class in `src/nn.py`, `cluster_gnn` |
| **GNN-T (our extension)** | Stable cluster formation | same GraphSAGE embedding, but k-means in window w starts from the clusters of window w-1 | Stability 0.965, longest connectivity (629 s) and lifetime (855 s); NOT in the paper | `cluster_gnn_temporal` |

One-sentence summary: *K-means uses vehicle features, Spectral uses the link graph, GAE learns the graph, GraphSAGE learns a stability-aware graph embedding, and GNN-T adds memory of the previous window.*

## 2. Which file does what (implementation map)

| Stage | Files |
|---|---|
| Dataset collection | `scripts/collect_dataset.py` (download), `src/mobility.py` (ns-2/CSV loader, synthetic generator) |
| Preprocessing | `src/preprocess.py`, `scripts/prepare_data.py` -> `data/mobility_clean.csv`, `results/dataset_report.json` |
| Graph construction | `src/windows.py` (windows, 7 features, 200 m links), `src/graph_stats.py` -> `results/graph_statistics.csv` |
| GNN model | `src/nn.py` (GraphSAGE + GAE, NumPy, manual backprop) |
| Stable cluster formation | `src/clustering.py` (5 methods), `src/metrics.py` (cluster tracking, stability, T_conn, lifetime) |
| Cluster head selection | `src/cluster_head.py` (4 rules + metrics) -> `results/cluster_head_metrics.csv` |
| Performance evaluation | `run.py` (all methods), `scripts/sweep.py` (9 scenarios) -> `results/*.csv`, `results/figures/*.png` |
| UI | `export_dashboard.py` + `dashboard/template.html` -> `results/dashboard.html` |
| Testing | `tests/test_pipeline.py`, `tests/test_cluster_head.py`, `tests/ui_test.py` |

## 3. How to explain each image (`results/figures/`)

| Figure | What it shows | What to say |
|---|---|---|
| `training_loss.png` | Loss of GraphSAGE and GAE per epoch | The loss falls then flattens: the model has learned which vehicles stay linked. Not a measure of clustering quality. |
| `fig22_graph_statistics.png` | Degree, largest component and components per window | The graphs are sparse (mean degree 10.1); the network is split into a few components, so clusters must live inside components. |
| `fig10_connectivity_duration.png` | Seconds a cluster is one connected 200 m graph | **Main result.** GNN-T longest (629 s), K-means 51 s: K-means groups are not reachable. |
| `fig12_cluster_lifetime.png` | How long a tracked cluster lives | GNN-T 855 s of 900 s; GAE only 250 s. |
| `fig11_vehicles_leaving_over_time.png` | % of vehicles that switch cluster at each window step (one run, seed 42) | GAE jumps up to 40 %; GNN-T stays near 3 %. Lower and flatter = more stable. |
| `fig15_leaving_boxplot.png` | Same data as a box plot | Short box + low median = consistent stability. |
| `fig14_multi_metric.png` | Stability, connected ratio, silhouette | K-means: high stability, near-zero connected ratio. Do NOT use silhouette as proof: it is measured in K-means' own feature space. |
| `fig13_cluster_size.png`, `fig17_clusters_over_time.png` | Cluster sizes and number of clusters per window | Balanced sizes and a steady number of clusters give a predictable network view. |
| `fig16_lifetime_distribution.png` | Histogram of lifetimes | Bars further right = longer-lived clusters. |
| `fig20_ch_strategies.png` | 4 cluster-head rules on GNN-T clusters | Proposed: head changes least (13 %), longest tenure (193 s), coverage 53 %. |
| `fig21_ch_by_method.png` | Proposed head rule on each clustering method | Head quality depends on cluster quality: better clusters, better heads. |
| `fig23_scenario_sweep.png` | Stability / connected ratio for 60-250 vehicles x 60-120 km/h | GNN-T stays 0.86-0.98; at least as stable as the paper GNN in 9/9 scenarios. |
| `results/dashboard.html` | Interactive map | Live demo: set vehicles and speed, switch methods, yellow H = cluster head. |

## 4. Results tables

| Method | Stability | Leaving % | T_conn (s) | Connected ratio | Lifetime (s) |
|---|---|---|---|---|---|
| KMEANS | 0.959 | 4.148 | 51.274 | 0.087 | 588.468 |
| SPECTRAL | 0.965 | 3.533 | 489.444 | 0.816 | 600.000 |
| GAE | 0.770 | 23.018 | 116.748 | 0.468 | 249.538 |
| GNN | 0.908 | 9.190 | 328.846 | 0.618 | 529.154 |
| GNN-T | 0.965 | 3.499 | 628.883 | 0.735 | 855.000 |

| Head rule | Change % | Tenure s | 1-hop coverage % | Reach % (PDR proxy) | Control msgs/window |
|---|---|---|---|---|---|
| Random | 95.2 | 32.5 | 42.2 | 84.4 | 149.6 |
| Lowest-ID | 21.4 | 128.6 | 33.7 | 80.4 | 34.0 |
| Weighted | 32.1 | 90.0 | 53.8 | 85.7 | 49.6 |
| Proposed | 13.1 | 192.9 | 52.6 | 85.7 | 22.8 |

Dataset report: 144,145 records, 150 vehicles, 0 rows removed. Graphs: mean degree 10.1, largest component 74 %.

## 5. If the panel asks about the CONFUSION MATRIX

**Short answer to give:**
> "Sir/Madam, a confusion matrix needs ground-truth class labels. Our clustering is unsupervised: there is no true cluster label for each vehicle, so a confusion matrix, accuracy, precision, recall or F1 are not defined for it. We therefore evaluate with unsupervised and temporal metrics: cluster stability, connectivity duration, lifetime, cluster-head tenure and coverage, plus silhouette."

Points to add if they push:
- A confusion matrix compares **predicted** and **true** classes (TP, FP, TN, FN). Clusters have arbitrary numbers (cluster 3 in one window is not cluster 3 in the next), so there is nothing to compare with.
- The base paper reports 99.4 % accuracy and a confusion matrix (its Fig. 9) against vehicle "behaviour classes" (Platoon_Core, Stable_Group ...) but does not explain how those labels were made; its K-means accuracy is 87 % in Table 3 and about 0.23 in Fig. 7, so we did not copy that metric.
- If labels existed (for example rule-based platoon labels), we would report Adjusted Rand Index / NMI. That is future work, not done in this project.
- Our "confusion" substitute is **cluster tracking**: Hungarian matching of clusters between windows, which counts vehicles that stay or leave (`src/metrics.py`).

## 6. Other likely questions (short answers)

| Question | Answer |
|---|---|
| Why a GNN? | Traffic is a graph; a GNN uses a vehicle's features and its neighbours, so groups stay connected. |
| Why GraphSAGE? | Inductive: same weights work for any number of vehicles (dashboard uses 20-400). |
| What is stability? | 1 minus the share of vehicles that leave their tracked cluster between windows. |
| What is T_conn? | Seconds a cluster is one connected graph (200 m links). |
| How is the cluster head chosen? | Score = link persistence 0.35, reach 0.15, centrality 0.25, similar speed 0.25; the current head stays unless a challenger wins by 0.15 or it reaches fewer than 30 % of members. |
| Is PDR measured? | No. "Reach" (members connected to the head inside the cluster) is a delivery-ratio **proxy**; control messages are an overhead proxy. NS-3 is future work. |
| Real dataset? | `scripts/collect_dataset.py` downloads it; results here are on a simulated highway, the real-trace run is still to be done. |
| Did you reproduce 99.4 %? | No (see confusion matrix answer); our GNN-T gives 96.5 % stability. |
| What is GNN-T? | Our extension: warm-start k-means from the previous window; not in the paper. |

# GNN-Based Stable Clustering for Intelligent Vehicular Networks - COMPLETE PROJECT

| # | Project stage | Where |
|---|---|---|
| 1 | Dataset collection and preprocessing | `scripts/collect_dataset.py`, `scripts/prepare_data.py`, `src/mobility.py`, `src/preprocess.py` |
| 2 | Graph construction | `src/windows.py`, `src/graph_stats.py` |
| 3 | GNN model implementation | `src/nn.py` (GraphSAGE + GAE in NumPy) |
| 4 | Stable cluster formation | `src/clustering.py`, `src/metrics.py` (GNN-T, cluster tracking) |
| 5 | Cluster head selection | `src/cluster_head.py` |
| 6 | Performance evaluation | `run.py`, `scripts/sweep.py`, `results/` |
| 7 | UI development and testing | `dashboard/template.html`, `export_dashboard.py`, `tests/` |
| 8 | Documentation | `docs/PROJECT_DOCUMENTATION.md`, `docs/PRESENTATION_GUIDE.md`, `docs/USER_GUIDE_AND_TESTS.md`, `docs/presentation/*.pptx` |

Start with `docs/USER_GUIDE_AND_TESTS.md`. Note: the included results are on a simulated highway trace; run `python scripts/collect_dataset.py` (needs internet) to fetch the real dataset.

---

# GNN-Based Cluster-Stability for Intelligent Vehicular Networks (VANET / IVN)

Implementation of the method in *Nouri et al., "Improving clustering stability in intelligent
vehicular networks using Graph Neural Networks", Discover Networks (2026) 2:8*.

Pure **NumPy / SciPy / scikit-learn** (no PyTorch, no GPU, no internet needed). The GraphSAGE and
GAE models are hand-written with manual back-propagation (verified by a numerical gradient check in
`tests/`). Runs in ~10 s per seed on a laptop CPU.

---------------------------------------------------------------------------------------------------
## 1. Quick start

```bash
pip install -r requirements.txt
python run.py                         # synthetic highway trace (data/mobility_synthetic.tcl)
python run.py --runs 5                # repeat with 5 training seeds -> mean +/- std
python -m unittest discover -s tests  # smoke tests
```

Outputs go to `results/`: `summary_metrics.csv`, `summary_mean_std.csv` (with `--runs`),
`vehicles_leaving_per_window.csv`, `run_info.json` and `figures/*.png` (analogues of paper Figs. 10-19).

## 2. Running on the real mobility dataset

The paper's data (`Mobility_Routing.zip`, I-880 highway, SUMO + NS-3) is at
`github.com/akhtarnabeel/VANETS_Mobility_Dataset` (path in the paper's *Data availability* section).

1. Download and unzip it, put the file at `data/mobility.tcl`.
2. `python run.py --data data/mobility.tcl --warmup 0`

* Supported formats: **ns-2 mobility.tcl** (`$node_(i) set X_ ..`, `$ns_ at t "$node_(i) setdest x y speed"`)
  and **CSV** with columns `time,id,x,y[,lane]`.
* Lane is not in ns-2 files: by default `lane = round(y / 3.5)`. Use `--lane-mode none` if the
  road is not axis-aligned (e.g. curved I-880 geometry).
* Useful flags: `--K 6 --range 200 --window 60 --stride 30 --epochs 100 --train-frac 0.5 --runs 5`.
* If your trace is short (< 2 min) or has few simultaneous vehicles, lower `--window` / `--K`.

> **Note:** I could not download the dataset in my sandbox (no internet), so the included results
> are on a *synthetic* highway trace in the same ns-2 format (150 vehicles, 5 km start segment, 3 lanes,
> IDM car-following + lane changes, 960 s incl. 60 s warm-up). The parser is unit-tested on ns-2 and CSV
> inputs, but if your real file has an unusual layout, check the `[data]` / `[windows]` lines printed by
> `run.py` first (vehicle count, windows used, mean degree).

## 3. Pipeline and paper mapping

| Paper section | File | What it does |
|---|---|---|
| 3.1 / 3.2 graph + features | `src/windows.py` | 60 s windows, 30 s overlap; `X_v=[px,py,vx,vy,ax,ay,lane]`; edge if within 200 m (persistent in >= 50 % of snapshots) |
| 3.3 GraphSAGE | `src/nn.py` | 2 x SAGEConv (mean aggregation, CONCAT, W, ReLU), dropout, L2, Adam |
| 3.4 / Alg. 1 | `src/clustering.py` | K-means, Spectral, GAE, GNN (+ multi-restart k-means on embeddings) |
| 5 metrics | `src/metrics.py` | T_conn, cluster lifetime, vehicles leaving, stability, silhouette, cluster size |
| 6 figures | `src/plots.py` | bar / line / box / histogram plots |
| 4.1 data | `src/mobility.py` | ns-2/CSV loader + synthetic SUMO-like generator |

**Training** is unsupervised: vehicles linked in >= 90 % of a window's snapshots are positive pairs,
random pairs are negatives (GraphSAGE loss). The first 50 % of windows train the model; all windows
are then clustered inductively (temporal split, as in the paper's overfitting section).

**Cluster tracking.** Labels are re-assigned in every window, so clusters are matched between
consecutive windows with the Hungarian algorithm on Jaccard overlap (>= 0.3). Metrics:

* *Stability* = 1 - mean fraction of vehicles that leave their (tracked) cluster between windows
* *Lifetime* = seconds a tracked cluster exists; *T_conn* = seconds in which all its members form one connected 200 m-graph
* *Connected ratio* = T_conn / lifetime (easier to interpret than T_conn alone)
* *Silhouette* is computed in the **same** z-scored feature space for every method (fair comparison)

**GNN vs GNN-T.** `GNN` is the paper-faithful version (independent multi-restart k-means per window).
`GNN-T` is **my extension, not in the paper**: k-means on the same embeddings, warm-started from the
previous window's clusters. Baselines are not warm-started, so treat GNN-T as an extension row.

## 3b. Interactive map dashboard (cars + clusters on a real map)

```bash
python export_dashboard.py                                  # synthetic trace
python export_dashboard.py --data data/mobility.tcl --warmup 0   # your real dataset
```
Then open `results/dashboard.html` in Chrome or Edge (**internet needed** for map tiles, Leaflet and road lookup).

* Cars are drawn as small rotated rectangles on OpenStreetMap / dark / satellite tiles and **coloured by tracked cluster** -
  stable clusters keep their colour, unstable methods visibly flicker. White rings mark vehicles that switched cluster.
* **Custom simulation panel:** type the **number of vehicles (20-400)**, **vehicle speed (km/h)**, speed spread, lanes, K, communication range,
  duration and seed, press *Run simulation*; the page simulates the traffic (IDM car-following + lane changes), builds the 60 s windows, clusters
  with all 5 methods and replays the result on the map (1-4 s). It is a JavaScript re-implementation of the pipeline using the GraphSAGE/GAE weights
  trained in Python, applied without retraining, so numbers differ from the Python run. Use *Project run* to go back to the Python results.
* Choose the method (K-means, Spectral, GAE, GNN, GNN-T), play/pause, speed 1-20x, time slider, cluster areas, 200 m links.
* Live cards: window number, clusters, **clusters connected right now**, vehicles that switched, mean speed; plus the results table and a leaving-% chart.
* **Road placement:** "Along real road" looks up a real driving route online (default Oakland Coliseum -> Milpitas, roughly I-880) and
  places the trace along it. Change the start/end lat/lon and press *Apply* if the road is wrong. "Direct" mode places local metres
  around the start point (use for a real 2-D trace in projected metres).
* The movement is the project's trace placed on the map - it is not live GPS from real cars.

## 4. Results from my run (synthetic trace; means over 5 training seeds, `python run.py --runs 5`)

| Method | Stability | Leaving % | T_conn (s) | Conn. ratio | Lifetime (s) |
|---|---|---|---|---|---|
| K-means | 0.959 +/- 0.011 | 4.1 | 51 | 0.09 | 588 |
| Spectral | 0.965 | 3.5 | 489 | 0.82 | 600 |
| GAE | 0.770 +/- 0.015 | 23.0 | 117 | 0.47 | 250 |
| GNN (paper-faithful) | 0.908 +/- 0.013 | 9.2 | 329 | 0.62 | 529 |
| **GNN-T (extension)** | **0.965 +/- 0.007** | 3.5 | **629** | 0.74 | **855** |

**How to read this honestly**

* The paper's headline numbers (99.4 % accuracy, 890 s connectivity, 0.94 stability) are **not
  reproduced exactly**, and a different dataset/seed will give different values. Don't present these
  as the paper's numbers.
* K-means looks very *stable* but its clusters are almost never *connected* (conn. ratio 0.09):
  it groups vehicles by feature similarity, not reachability. This is the best argument for graph-based methods.
* On this trace spectral clustering is a strong baseline, and the paper-faithful GNN does **not** beat it on
  stability; only GNN-T matches it on stability while giving the longest connectivity and lifetime.
* "Accuracy" (99.4 %) is not defined for unsupervised clustering without ground-truth labels, so it is not computed here.

## 5. Points to be ready for in a viva (inconsistencies in the paper)

* Accuracy for K-means is 87 % in Table 3 but ~0.23 in Fig. 7 / Fig. 14.
* Connectivity duration (890 s) is larger than average cluster lifetime (755 s), although a cluster cannot stay connected longer than it exists.
* Sect. 6.3-D calls 890 s the *cluster lifetime* (755 s elsewhere) and says it "surpasses" the 15-minute target, but 890 s < 900 s; the target is just the simulation length.
* Table 1 lists a "duplicate" row (#4) and the text cites [10] for Hu & Lee, which is ref [12] in the list.
* The paper compares with Hu & Lee's 12 s lifetime vs 750 s here: different metrics/scenarios, so not a like-for-like comparison.
* Simulation says "3 lanes in each direction", but the dataset folder is named `Highway_I880-S` (apparently one direction) - check this against the real file.
* Text quotes K-means ~500 s / Spectral 480 s connectivity, Table 3 says 480 / 580.

## 6. Project layout

```
run.py                  entry point (CLI)
export_dashboard.py     builds results/dashboard.html (map dashboard)
dashboard/template.html dashboard page template
config.py               all defaults (paper settings)
src/ mobility.py windows.py nn.py clustering.py metrics.py plots.py
data/mobility_synthetic.tcl      sample trace (put your real mobility.tcl here too)
results/                         outputs of the run above
tests/test_pipeline.py           parser, windows, gradient-check, full pipeline
```

## 7. Ideas for extending the project

Temporal attention (paper's future work) · inference-latency measurement · GPS-noise / packet-loss robustness
experiments (drop random edges, add position noise in `windows.py`) · sweeps over K, range, density.

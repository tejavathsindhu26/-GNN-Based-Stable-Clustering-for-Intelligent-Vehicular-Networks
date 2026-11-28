"""Unit tests: preprocessing, graph statistics and cluster-head selection.
Run from the project root:  python -m unittest discover -s tests -v"""
import os, sys, tempfile, unittest
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from run import evaluate_all_ch, run_once
from src.cluster_head import STRATEGIES, select_cluster_heads, evaluate_cluster_heads
from src.graph_stats import graph_statistics
from src.mobility import generate_synthetic_tcl, load_trace
from src.preprocess import validate_and_clean
from src.windows import build_windows


class TestStages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.mkdtemp(); cls.tcl = os.path.join(tmp, "m.tcl")
        generate_synthetic_tcl(cls.tcl, n_vehicles=80, road_len=80 * 33.3, duration=360, seed=5)
        cls.cfg = Config(data_path=cls.tcl, K=4, warmup=30, epochs=20)
        cls.windows = build_windows(load_trace(cls.tcl), cls.cfg, verbose=False)
        cls.summary, cls.per, _ = run_once(cls.cfg, cls.windows, verbose=False)

    # ---- stage 1: preprocessing ----
    def test_preprocess_removes_bad_rows(self):
        t = np.arange(0, 40.0)
        df = pd.DataFrame({"t": t, "id": 1, "x": t * 20.0, "y": 0.0})
        df = pd.concat([df, df.iloc[[5]], pd.DataFrame({"t": [50.0], "id": [1], "x": [1e6], "y": [0.0]}),
                        pd.DataFrame({"t": [3.0], "id": [2], "x": [0.0], "y": [0.0]})], ignore_index=True)
        df.loc[len(df)] = [np.nan, 1, 0, 0]
        clean, rep = validate_and_clean(df, min_samples=10, min_vehicles=1)
        self.assertEqual(rep["removed_duplicates"], 1)
        self.assertEqual(rep["removed_nan"], 1)
        self.assertGreaterEqual(rep["removed_speed_outliers"], 1)      # the 1e6 m jump
        self.assertEqual(rep["removed_short_trajectories"], 1)          # vehicle 2 has 1 sample
        self.assertEqual(clean["id"].nunique(), 1)

    # ---- stage 2: graph construction ----
    def test_graph_statistics(self):
        gs = graph_statistics(self.windows)
        self.assertEqual(len(gs), len(self.windows))
        self.assertTrue((gs.largest_cc_pct > 0).all() and (gs.largest_cc_pct <= 100).all())
        self.assertTrue((gs.density >= 0).all() and (gs.density <= 1).all())

    # ---- stage 5: cluster-head selection ----
    def test_one_head_per_cluster_and_member_of_cluster(self):
        for st in STRATEGIES:
            chs = select_cluster_heads(self.windows, self.per["GNN-T"]["chain_ids"], self.cfg, st, seed=1)
            for w, win in enumerate(self.windows):
                ids = np.asarray(self.per["GNN-T"]["chain_ids"][w])
                for cid, loc in chs[w].items():
                    self.assertEqual(ids[loc], cid, f"{st}: CH must belong to its own cluster")

    def test_lowest_id_picks_smallest_vehicle(self):
        chs = select_cluster_heads(self.windows, self.per["GNN-T"]["chain_ids"], self.cfg, "Lowest-ID")
        ids = np.asarray(self.per["GNN-T"]["chain_ids"][0])
        for cid, loc in chs[0].items():
            self.assertEqual(self.windows[0].veh[loc], self.windows[0].veh[ids == cid].min())

    def test_proposed_is_more_stable_than_random_and_weighted(self):
        rows, _ = evaluate_all_ch(self.cfg, self.windows, self.per)
        d = {(r["method"], r["strategy"]): r for r in rows}
        p, r, w = d[("GNN-T", "Proposed")], d[("GNN-T", "Random")], d[("GNN-T", "Weighted")]
        self.assertLess(p["ch_change_rate_pct"], r["ch_change_rate_pct"])
        self.assertLessEqual(p["ch_change_rate_pct"], w["ch_change_rate_pct"] + 1e-9)
        self.assertGreater(p["ch_tenure_s"], r["ch_tenure_s"])

    def test_metrics_in_range(self):
        rows, _ = evaluate_all_ch(self.cfg, self.windows, self.per)
        for r in rows:
            self.assertTrue(0 <= r["ch_coverage_pct"] <= 100 and 0 <= r["ch_reach_pct"] <= 100)
            self.assertGreaterEqual(r["control_msgs_per_window"], 0)


if __name__ == "__main__":
    unittest.main()

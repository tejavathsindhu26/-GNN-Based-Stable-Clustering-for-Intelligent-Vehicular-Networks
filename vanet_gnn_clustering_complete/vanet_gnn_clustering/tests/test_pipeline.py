"""Smoke tests: python -m unittest discover -s tests -v   (run from the project root)"""
import os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import Config
from src.mobility import generate_synthetic_tcl, load_trace, parse_ns2_tcl
from src.windows import build_windows
from src.nn import GraphSAGE, mean_norm
from run import run_once


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp()
        cls.tcl = os.path.join(cls.tmp, "m.tcl")
        generate_synthetic_tcl(cls.tcl, n_vehicles=60, duration=300, seed=3)
        cls.cfg = Config(data_path=cls.tcl, K=4, warmup=30, epochs=15)

    def test_parser_setdest_interpolation(self):
        p = os.path.join(self.tmp, "a.tcl")
        with open(p, "w") as fh:
            fh.write('$node_(0) set X_ 0.0\n$node_(0) set Y_ 0.0\n'
                     '$ns_ at 0.0 "$node_(0) setdest 100.0 0.0 10.0"\n')
        df = parse_ns2_tcl(p, 1.0)
        self.assertAlmostEqual(df[df.t == 5.0].x.iloc[0], 50.0, places=3)   # 10 m/s * 5 s
        self.assertAlmostEqual(df.x.max(), 100.0, places=3)

    def test_csv_and_tcl_agree(self):
        tr = load_trace(self.tcl)
        import pandas as pd
        rows = [(t, i, tr.X[k, j], tr.Y[k, j]) for k, t in enumerate(tr.times) for j, i in enumerate(tr.ids)
                if not np.isnan(tr.X[k, j])]
        csv = os.path.join(self.tmp, "m.csv")
        pd.DataFrame(rows, columns=["time", "id", "x", "y"]).to_csv(csv, index=False)
        tr2 = load_trace(csv)
        self.assertTrue(np.allclose(np.nan_to_num(tr.X), np.nan_to_num(tr2.X)))

    def test_windows(self):
        w = build_windows(load_trace(self.tcl), self.cfg, verbose=False)
        self.assertGreaterEqual(len(w), 3)
        self.assertTrue(np.allclose(w[0].A, w[0].A.T))
        self.assertEqual(w[0].feats.shape[1], 7)

    def test_sage_gradients(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(12, 7)); A = np.triu((rng.random((12, 12)) < .3).astype(float), 1); A += A.T
        m = GraphSAGE(7, 8, 5, dropout=0.0); Am = mean_norm(A)
        pos = (np.array([0, 1]), np.array([3, 4])); neg = (np.array([0, 6]), np.array([8, 9]))
        En, c = m.forward(X, Am); _, dEn = m._pair_loss(En, pos, neg); g = m.backward(dEn, c)
        e = 1e-6; idx = (2, 3)
        m.p["W1"][idx] += e; l1 = m._pair_loss(m.forward(X, Am)[0], pos, neg)[0]
        m.p["W1"][idx] -= 2 * e; l2 = m._pair_loss(m.forward(X, Am)[0], pos, neg)[0]
        self.assertAlmostEqual(g["W1"][idx], (l1 - l2) / (2 * e), places=5)

    def test_full_run(self):
        w = build_windows(load_trace(self.tcl), self.cfg, verbose=False)
        summary, per, _ = run_once(self.cfg, w, verbose=False)
        for m, s in summary.items():
            self.assertTrue(0 <= s["stability_score"] <= 1, m)
            self.assertLessEqual(s["connectivity_duration_s"], s["avg_cluster_lifetime_s"] + 1e-6, m)


if __name__ == "__main__":
    unittest.main()

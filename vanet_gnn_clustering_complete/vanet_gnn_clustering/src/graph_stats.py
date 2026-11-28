"""Graph statistics per window (stage 2: graph construction)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def graph_statistics(windows) -> pd.DataFrame:
    rows = []
    for w in windows:
        n = w.n
        A = w.A
        edges = int(A.sum() / 2)
        deg = A.sum(1)
        ncomp, lab = connected_components(csr_matrix(A), directed=False)
        sizes = np.bincount(lab)
        rows.append({"window": w.index, "t_start": w.t_start, "nodes": n, "edges": edges,
                     "avg_degree": float(deg.mean()), "isolated_nodes": int((deg == 0).sum()),
                     "components": int(ncomp), "largest_cc_pct": float(100 * sizes.max() / n),
                     "density": float(2 * edges / max(n * (n - 1), 1))})
    return pd.DataFrame(rows)

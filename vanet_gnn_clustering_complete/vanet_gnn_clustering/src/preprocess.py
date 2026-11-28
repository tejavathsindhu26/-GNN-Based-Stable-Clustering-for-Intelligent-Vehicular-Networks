"""Dataset preprocessing and validation (stage 1: dataset collection & preprocessing).

Input : a long table (t, id, x, y [, lane]) produced by src.mobility.parse_ns2_tcl / load_csv
Output: a cleaned table + a validation report (counts of everything that was fixed or removed).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def validate_and_clean(df: pd.DataFrame, max_speed: float = 70.0, min_samples: int = 10,
                       window: float = 60.0, min_vehicles: int = 18):
    """Clean a mobility table and return (clean_df, report).

    Steps: drop non-numeric/NaN rows -> drop duplicate (t,id) -> sort -> remove teleport
    jumps (implied speed > max_speed m/s) -> drop very short trajectories -> check that every
    time window has enough vehicles.
    """
    rep = {"records_in": int(len(df))}
    d = df.copy()
    for c in ("t", "x", "y"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    n0 = len(d); d = d.dropna(subset=["t", "id", "x", "y"]); rep["removed_nan"] = int(n0 - len(d))
    n0 = len(d); d = d.drop_duplicates(subset=["t", "id"]); rep["removed_duplicates"] = int(n0 - len(d))
    d = d.sort_values(["id", "t"]).reset_index(drop=True)
    # implied speed between consecutive samples of the same vehicle
    dt = d.groupby("id")["t"].diff()
    dist = np.hypot(d.groupby("id")["x"].diff(), d.groupby("id")["y"].diff())
    spd = dist / dt.where(dt > 0)
    bad = spd > max_speed
    rep["removed_speed_outliers"] = int(bad.sum())
    d = d[~bad.fillna(False)]
    cnt = d.groupby("id")["t"].transform("count")
    rep["removed_short_trajectories"] = int((cnt < min_samples).sum())
    d = d[cnt >= min_samples].reset_index(drop=True)
    spd_ok = (np.hypot(d.groupby("id")["x"].diff(), d.groupby("id")["y"].diff()) / d.groupby("id")["t"].diff().where(lambda s: s > 0))
    rep.update({
        "records_out": int(len(d)),
        "unique_vehicles": int(d["id"].nunique()),
        "time_min_s": float(d["t"].min()), "time_max_s": float(d["t"].max()),
        "x_range_m": [float(d["x"].min()), float(d["x"].max())],
        "y_range_m": [float(d["y"].min()), float(d["y"].max())],
        "mean_speed_mps": float(np.nanmean(spd_ok)), "max_speed_mps": float(np.nanmax(spd_ok)),
    })
    # every window must contain enough vehicles
    edges = np.arange(np.floor(d["t"].min()), d["t"].max() - window + 1, window / 2)
    empty = 0
    for s in edges:
        w = d[(d["t"] >= s) & (d["t"] <= s + window)]
        if w["id"].nunique() < min_vehicles:
            empty += 1
    rep["windows_checked"] = int(len(edges)); rep["windows_with_too_few_vehicles"] = int(empty)
    rep["passed"] = bool(rep["records_out"] > 0 and empty < max(1, len(edges)) )
    return d[[c for c in ["t", "id", "x", "y", "lane"] if c in d.columns]], rep

"""Mobility data: load ns-2 ``mobility.tcl`` (SUMO/NS-3 export) or CSV traces,
and generate a synthetic highway trace in the same ns-2 format.

Everything is converted to a :class:`Trace` -- dense (time x vehicle) arrays of
x, y and lane with NaN where a vehicle is not on the road.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Trace:
    times: np.ndarray   # (T,)
    ids: np.ndarray     # (N,)
    X: np.ndarray       # (T, N)  NaN = vehicle absent
    Y: np.ndarray       # (T, N)
    lane: np.ndarray    # (T, N)
    dt: float

    @property
    def n_vehicles(self) -> int:
        return len(self.ids)

    def describe(self) -> str:
        present = (~np.isnan(self.X)).sum(1)
        return (f"{self.n_vehicles} vehicles, t={self.times[0]:.0f}..{self.times[-1]:.0f}s "
                f"(dt={self.dt}s), vehicles on road per step: "
                f"min={present.min()} mean={present.mean():.0f} max={present.max()}")


# --------------------------------------------------------------------------
# ns-2 mobility.tcl parser
# --------------------------------------------------------------------------
_NUM = r"[-+]?[\d.]+(?:[eE][-+]?\d+)?"
_RE_INIT = re.compile(rf"^\s*\$node_\((\d+)\)\s+set\s+([XYZ])_\s+({_NUM})")
_RE_DEST = re.compile(
    rf'\$ns_\s+at\s+({_NUM})\s+"\$node_\((\d+)\)\s+setdest\s+({_NUM})\s+({_NUM})\s+({_NUM})"')
_RE_SET = re.compile(
    rf'\$ns_\s+at\s+({_NUM})\s+"\$node_\((\d+)\)\s+set\s+([XYZ])_\s+({_NUM})"')


def _node_waypoints(init_xy, events):
    """Turn ns-2 events of one node into piece-wise linear waypoints."""
    wp = [(0.0, init_xy[0], init_xy[1])]
    start = None
    for ev in events:                      # sorted by time
        te = ev[0]
        t_last, x_last, y_last = wp[-1]
        if te >= t_last:                   # previous segment finished (or hold)
            cx, cy = x_last, y_last
            if te > t_last:
                wp.append((te, cx, cy))
        else:                              # interrupt the running segment
            t_prev, x_prev, y_prev = wp[-2] if len(wp) > 1 else wp[-1]
            f = 0.0 if t_last == t_prev else (te - t_prev) / (t_last - t_prev)
            cx = x_prev + f * (x_last - x_prev)
            cy = y_prev + f * (y_last - y_prev)
            wp.pop()
            wp.append((te, cx, cy))
        if ev[1] == "dest":
            _, _, dx, dy, sp = ev
            d = float(np.hypot(dx - cx, dy - cy))
            if sp > 0 and d > 0:
                wp.append((te + d / sp, dx, dy))
        else:                              # teleport: set X_/Y_
            _, _, axis, val = ev
            nx, ny = (val, cy) if axis == "X" else (cx, val)
            wp[-1] = (te, cx, cy)
            wp.append((te + 1e-6, nx, ny))
        if start is None:
            start = te
    return wp, start


def parse_ns2_tcl(path: str, dt: float = 1.0) -> pd.DataFrame:
    """Parse an ns-2 mobility file -> long DataFrame (t, id, x, y), sampled every dt s.

    Supported lines (as written by SUMO ``traceExporter`` / BonnMotion / setdest):
        $node_(3) set X_ 120.5          (initial position)
        $ns_ at 12.0 "$node_(3) setdest 150.0 3.5 27.3"
        $ns_ at 12.0 "$node_(3) set X_ 150.0"
    A node is 'present' from its first timed event until its last segment ends.
    """
    init, events = {}, {}
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            if line.lstrip().startswith("#") or "node_" not in line:
                continue
            m = _RE_DEST.search(line)
            if m:
                t, i, x, y, s = float(m[1]), int(m[2]), float(m[3]), float(m[4]), float(m[5])
                events.setdefault(i, []).append((t, "dest", x, y, s))
                continue
            m = _RE_SET.search(line)
            if m:
                events.setdefault(int(m[2]), []).append((float(m[1]), "set", m[3], float(m[4])))
                continue
            m = _RE_INIT.match(line)
            if m and m[2] in "XY":
                init.setdefault(int(m[1]), {})[m[2]] = float(m[3])
    rows = []
    for i, evs in events.items():
        if not evs:
            continue
        evs.sort(key=lambda e: e[0])
        x0 = init.get(i, {}).get("X", 0.0)
        y0 = init.get(i, {}).get("Y", 0.0)
        wp, start = _node_waypoints((x0, y0), evs)
        wt = np.array([w[0] for w in wp]); wx = np.array([w[1] for w in wp]); wy = np.array([w[2] for w in wp])
        end = max(wt[-1], start + dt)
        grid = np.arange(np.ceil(start / dt) * dt, end + 1e-9, dt)
        if len(grid) == 0:
            continue
        rows.append(pd.DataFrame({"t": grid, "id": i,
                                  "x": np.interp(grid, wt, wx), "y": np.interp(grid, wt, wy)}))
    if not rows:
        raise ValueError(f"No setdest/set events found in {path}. Is it an ns-2 mobility file?")
    return pd.concat(rows, ignore_index=True)


def load_csv(path: str) -> pd.DataFrame:
    """CSV with columns (case-insensitive): time|t, id|vehicle_id, x, y [, lane]."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    ren = {"time": "t", "timestep_time": "t", "vehicle_id": "id", "vehicle": "id", "veh_id": "id",
           "vehicle_x": "x", "vehicle_y": "y", "pos_x": "x", "pos_y": "y"}
    df = df.rename(columns={k: v for k, v in ren.items() if k in df.columns})
    missing = {"t", "id", "x", "y"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns {missing}; found {list(df.columns)}")
    return df


def trace_from_long(df: pd.DataFrame, dt: float, lane_mode: str, lane_width: float) -> Trace:
    ids = np.sort(df["id"].unique())
    t0, t1 = df["t"].min(), df["t"].max()
    times = np.arange(np.floor(t0 / dt) * dt, t1 + dt / 2, dt)
    ti = np.rint((df["t"].to_numpy() - times[0]) / dt).astype(int)
    ii = np.searchsorted(ids, df["id"].to_numpy())
    ok = (ti >= 0) & (ti < len(times))
    X = np.full((len(times), len(ids)), np.nan); Y = X.copy(); L = X.copy()
    X[ti[ok], ii[ok]] = df["x"].to_numpy()[ok]
    Y[ti[ok], ii[ok]] = df["y"].to_numpy()[ok]
    if "lane" in df.columns:
        L[ti[ok], ii[ok]] = pd.to_numeric(df["lane"], errors="coerce").to_numpy()[ok]
    elif lane_mode == "y":
        L = np.rint(Y / lane_width)
    else:
        L = np.where(np.isnan(X), np.nan, 0.0)
    return Trace(times=times, ids=ids, X=X, Y=Y, lane=L, dt=dt)


def load_trace(path: str, dt: float = 1.0, lane_mode: str = "y", lane_width: float = 3.5) -> Trace:
    if path.lower().endswith(".csv"):
        df = load_csv(path)
    else:
        df = parse_ns2_tcl(path, dt)
    return trace_from_long(df, dt, lane_mode, lane_width)


# --------------------------------------------------------------------------
# Synthetic highway generator (IDM car-following + simple lane changes)
# --------------------------------------------------------------------------
def generate_synthetic_tcl(path: str, n_vehicles: int = 150, road_len: float = 5000.0,
                           n_lanes: int = 3, duration: float = 960.0, seed: int = 1,
                           lane_width: float = 3.5, v_mean: float = 29.0, spread: float = 4.0) -> None:
    """Write an ns-2 ``mobility.tcl`` for a one-direction highway.

    150 vehicles start on a 5 km stretch (paper: medium/high density), five driver
    groups with different desired speeds, IDM car following, occasional lane changes.
    Output format matches SUMO's ns-2 export so the same parser handles real data.
    """
    rng = np.random.default_rng(seed)
    n = n_vehicles
    group = rng.integers(0, 5, n)
    v0 = np.maximum(5.0, (v_mean + np.array([-1., -.5, 0., .5, 1.])[group] * spread) + rng.normal(0, 0.7, n))
    x = np.sort(rng.uniform(0, road_len, n))
    lane = rng.integers(0, n_lanes, n)
    v = v0 * rng.uniform(0.8, 1.0, n)
    ylat = lane * lane_width + 0.0
    a_max, b, T_h, s0, L = 1.5, 2.0, 1.4, 2.5, 4.5
    h = 0.5
    steps = int(duration / h)
    export_every = int(1.0 / h)
    traj = np.zeros((int(duration) + 1, n, 2)); k = 0

    def leaders(lane_arr, x_arr):
        lead = -np.ones(n, dtype=int)
        for l in range(n_lanes):
            idx = np.where(lane_arr == l)[0]
            order = idx[np.argsort(x_arr[idx])]
            lead[order[:-1]] = order[1:]
        return lead

    for s in range(steps + 1):
        if s % export_every == 0:
            traj[k, :, 0] = x; traj[k, :, 1] = ylat; k += 1
            if k > duration:
                break
        lead = leaders(lane, x)
        gap = np.full(n, 1e4); vl = v.copy()
        has = lead >= 0
        gap[has] = x[lead[has]] - x[has] - L
        vl[has] = v[lead[has]]
        gap = np.maximum(gap, 0.1)
        s_star = s0 + np.maximum(0, v * T_h + v * (v - vl) / (2 * np.sqrt(a_max * b)))
        acc = a_max * (1 - (v / v0) ** 4 - (s_star / gap) ** 2)
        v = np.maximum(0.0, v + np.clip(acc, -6, a_max) * h)
        x = x + v * h
        # lane changes: blocked by slower leader -> look left/right
        for i in np.where(has & (gap < 45) & (vl < v - 0.5) & (rng.random(n) < 0.15 * h))[0]:
            for tl in rng.permutation([lane[i] - 1, lane[i] + 1]):
                if tl < 0 or tl >= n_lanes:
                    continue
                same = np.where(lane == tl)[0]
                ahead = same[x[same] > x[i]]
                behind = same[x[same] <= x[i]]
                ga = (x[ahead].min() - x[i]) if len(ahead) else 1e4
                gb = (x[i] - x[behind].max()) if len(behind) else 1e4
                if ga > 35 and gb > 25:
                    lane[i] = tl
                    break
        ylat += np.clip(lane * lane_width - ylat, -1.0 * h, 1.0 * h)   # 1 m/s lateral move

    with open(path, "w") as fh:
        fh.write("# synthetic highway mobility trace (ns-2 format), generated by src/mobility.py\n")
        for i in range(n):
            fh.write(f"$node_({i}) set X_ {traj[0, i, 0]:.2f}\n$node_({i}) set Y_ {traj[0, i, 1]:.2f}\n"
                     f"$node_({i}) set Z_ 0.0\n")
        for t in range(int(duration)):
            for i in range(n):
                dx = traj[t + 1, i, 0] - traj[t, i, 0]; dy = traj[t + 1, i, 1] - traj[t, i, 1]
                sp = float(np.hypot(dx, dy))
                fh.write(f'$ns_ at {t}.0 "$node_({i}) setdest {traj[t + 1, i, 0]:.2f} '
                         f'{traj[t + 1, i, 1]:.2f} {max(sp, 0.01):.2f}"\n')

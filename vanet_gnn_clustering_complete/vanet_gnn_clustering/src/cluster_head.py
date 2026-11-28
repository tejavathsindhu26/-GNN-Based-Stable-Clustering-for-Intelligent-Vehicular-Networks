"""Cluster-head (CH) selection and evaluation (stage 5).

Each stable (tracked) cluster elects ONE cluster head per window. Four strategies are compared:

  Random     - a random member (lower bound)
  Lowest-ID  - the member with the smallest vehicle id (classic MANET rule)
  Weighted   - best weighted score every window, no memory
                (the weighted position/speed rule found in the VANET literature, paper Sec. 2.1)
  Proposed   - same score + hysteresis + connectivity check: the incumbent CH keeps its role
                unless a challenger beats it by `ch_margin` or the incumbent can no longer reach
                at least `ch_min_reach` of its cluster. This gives long CH tenure.

Member score (all terms in [0,1], computed from the window graph, nothing else is needed):
  persistence  mean fraction of snapshots in which the member is linked (<=200 m) to its cluster mates
  reach        share of cluster mates linked to it in the persistent graph (1-hop coverage)
  central      1 - distance to the cluster centroid / largest such distance
  speed        1 - |speed - cluster mean speed| / largest such deviation  (low relative mobility)
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

STRATEGIES = ["Random", "Lowest-ID", "Weighted", "Proposed"]


def member_scores(win, members, cfg):
    """Score vector for the local indices `members` of one cluster in one window."""
    m = np.asarray(members)
    k = len(m)
    sub_f = win.frac[np.ix_(m, m)]
    sub_a = win.A[np.ix_(m, m)]
    denom = max(k - 1, 1)
    persist = sub_f.sum(1) / denom
    reach = sub_a.sum(1) / denom
    pos = win.feats[m][:, :2]
    d = np.linalg.norm(pos - pos.mean(0), axis=1)
    central = 1 - d / (d.max() + 1e-9)
    spd = np.hypot(win.feats[m, 2], win.feats[m, 3])
    dev = np.abs(spd - spd.mean())
    speed = 1 - dev / (dev.max() + 1e-9)
    score = (cfg.ch_w_persist * persist + cfg.ch_w_reach * reach +
             cfg.ch_w_central * central + cfg.ch_w_speed * speed)
    return score, reach


def select_cluster_heads(windows, chain_ids, cfg, strategy, seed=0):
    """Return a list (one per window) of {chain_id: local vehicle index of the CH}."""
    rng = np.random.default_rng(seed)
    out, prev = [], {}
    for w, win in enumerate(windows):
        cur = {}
        ids = np.asarray(chain_ids[w])
        for cid in np.unique(ids[ids >= 0]):
            mem = np.where(ids == cid)[0]
            if len(mem) < 2:
                continue
            if strategy == "Random":
                cur[int(cid)] = int(rng.choice(mem))
            elif strategy == "Lowest-ID":
                cur[int(cid)] = int(mem[np.argmin(win.veh[mem])])
            else:
                score, reach = member_scores(win, mem, cfg)
                best = int(np.argmax(score))
                choice = best
                if strategy == "Proposed" and int(cid) in prev:
                    inc_global = prev[int(cid)]
                    pos = np.where(win.veh[mem] == inc_global)[0]
                    if len(pos):
                        j = int(pos[0])
                        healthy = reach[j] >= cfg.ch_min_reach
                        if healthy and score[j] + cfg.ch_margin >= score[best]:
                            choice = j
                cur[int(cid)] = int(mem[choice])
        out.append(cur)
        prev = {cid: int(windows[w].veh[loc]) for cid, loc in cur.items()}
    return out


def evaluate_cluster_heads(windows, chain_ids, chs, cfg):
    """CH metrics: change rate, tenure, 1-hop coverage, reachability (PDR proxy), control overhead."""
    W = len(windows)
    own = np.array([w.own_hi - w.own_lo for w in windows])
    seq = {}                                    # chain -> [(w, global CH id)]
    for w in range(W):
        for cid, loc in chs[w].items():
            seq.setdefault(cid, []).append((w, int(windows[w].veh[loc])))
    changes = trans = 0
    runs = []
    for cid, lst in seq.items():
        run_t = own[lst[0][0]]
        for (w0, c0), (w1, c1) in zip(lst, lst[1:]):
            if w1 == w0 + 1:
                trans += 1
                if c1 != c0:
                    changes += 1
                    runs.append(run_t); run_t = own[w1]
                else:
                    run_t += own[w1]
            else:                                # chain interrupted
                runs.append(run_t); run_t = own[w1]
        runs.append(run_t)
    cov, reach = [], []
    for w, win in enumerate(windows):
        ids = np.asarray(chain_ids[w])
        for cid, loc in chs[w].items():
            mem = np.where(ids == cid)[0]
            others = mem[mem != loc]
            if len(others) == 0:
                continue
            cov.append(win.A[loc, others].mean())
            sub = win.A[np.ix_(mem, mem)]
            _, lab = connected_components(csr_matrix(sub), directed=False)
            lc = lab[list(mem).index(loc)]
            reach.append(np.mean(lab[[list(mem).index(o) for o in others]] == lc))
    # control overhead proxy: 1 message per vehicle that joins/leaves a cluster,
    # plus one announcement per member whenever a CH changes
    msgs = []
    for w in range(1, W):
        a, b = np.asarray(chain_ids[w - 1]), np.asarray(chain_ids[w])
        pa = dict(zip(windows[w - 1].veh, a)); sw = 0
        for g, c in zip(windows[w].veh, b):
            if pa.get(g, -2) != c:
                sw += 1
        ann = 0
        for cid, loc in chs[w].items():
            if cid in chs[w - 1] and windows[w - 1].veh[chs[w - 1][cid]] != windows[w].veh[loc]:
                ann += int((b == cid).sum())
        msgs.append(sw + ann)
    return {"ch_change_rate_pct": 100 * changes / max(trans, 1), "ch_tenure_s": float(np.mean(runs)) if runs else 0.0,
            "ch_coverage_pct": 100 * float(np.mean(cov)) if cov else 0.0,
            "ch_reach_pct": 100 * float(np.mean(reach)) if reach else 0.0,
            "control_msgs_per_window": float(np.mean(msgs)) if msgs else 0.0}

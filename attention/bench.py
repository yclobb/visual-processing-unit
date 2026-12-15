"""Benchmark the attention searchers on the toy world, the doc's way: tune constants per searcher on
training seeds (B=16), then score on 30 fresh seeds at B = 8, 16, 32. Prints mean recall +- SE."""
import itertools
import sys
import time
from dataclasses import replace

import numpy as np

from vpu_attention.searcher import Config
from vpu_attention.toy import run_greedy, run_random, run_searcher

TRAIN = range(0, 12)
TEST = range(1000, 1030)
BUDGETS = (8, 16, 32)

base = Config()
searchers = {
    "KR-UCT (sharing + head start)": replace(base),
    "KR-UCT, sharing off": replace(base, use_sharing=False),
    "Plain UCT (no sharing, no head start)": replace(base, use_sharing=False, use_head_start=False),
    "KR-UCT + depth pressure": replace(base, use_depth_pressure=True),
    "KR-UCT + z salience": replace(base, use_z_salience=True),
    "KR-UCT, plan depth 3 (MCTS lookahead)": replace(base, plan_depth=3, sims_per_look=24),
}
grid = {
    "C": [0.0, 0.003, 0.01, 0.03, 0.1, 0.3],
    "ell": [0.35, 0.5, 0.7, 1.0, 1.5],
    "stat_decay": [0.0, 0.25, 0.5, 0.8],
}
extra_grid = {
    "KR-UCT + depth pressure": {"gamma": [0.25, 0.5, 0.75, 0.9], "C": [0.003, 0.01, 0.03, 0.1, 0.3]},
    "KR-UCT + z salience": {"lam": [0.01, 0.03, 0.1, 0.3, 1.0]},
}


def mean_recall(cfg, seeds, B):
    return float(np.mean([run_searcher(cfg, s, B) for s in seeds]))


def tune(name, cfg, start=None):
    if start is not None:             # a flag switched on alone: tune only its own knobs on KR-UCT's optimum
        g = dict(extra_grid[name])
        cfg = replace(start, use_depth_pressure=cfg.use_depth_pressure, use_z_salience=cfg.use_z_salience)
        keys = list(g)
        best, best_cfg = -1, cfg
        for vals in itertools.product(*(g[k] for k in keys)):
            c = replace(cfg, **dict(zip(keys, vals)))
            r = mean_recall(c, TRAIN, 16)
            if r > best:
                best, best_cfg = r, c
        return best_cfg
    g = dict(grid)
    if not cfg.use_sharing:
        g["ell"] = [1.0]
    if cfg.plan_depth > 1:            # expensive: tune only around the one-step optimum later
        return None
    g.update(extra_grid.get(name, {}))
    keys = list(g)
    best, best_cfg = -1, cfg
    for vals in itertools.product(*(g[k] for k in keys)):
        c = replace(cfg, **dict(zip(keys, vals)))
        r = mean_recall(c, TRAIN, 16)
        if r > best:
            best, best_cfg = r, c
    return best_cfg


def main():
    t0 = time.time()
    tuned = {}
    for name, cfg in searchers.items():
        start = tuned.get("KR-UCT (sharing + head start)") if name in extra_grid else None
        tuned[name] = tune(name, cfg, start)
        if tuned[name] is not None:
            c = tuned[name]
            print(f"tuned {name}: C={c.C} ell={c.ell} decay={c.stat_decay} gamma={c.gamma} lam={c.lam}  ({time.time()-t0:.0f}s)", flush=True)
    kr = tuned["KR-UCT (sharing + head start)"]
    tuned["KR-UCT, plan depth 3 (MCTS lookahead)"] = replace(kr, plan_depth=3, sims_per_look=24)

    print(f"\nTest: 30 fresh seeds, recall per frame (mean +- SE)")
    print(f"{'searcher':42s}" + "".join(f"{'B='+str(b):>16s}" for b in BUDGETS))
    results = {}
    rows = list(tuned.items()) + [("Greedy (region hint)", None), ("Random", None)]
    for name, cfg in rows:
        cells, per_b = [], {}
        for B in BUDGETS:
            if name.startswith("Greedy"):
                v = [run_greedy(s, B) for s in TEST]
            elif name == "Random":
                v = [run_random(s, B) for s in TEST]
            else:
                v = [run_searcher(cfg, s, B) for s in TEST]
            per_b[B] = np.array(v)
            cells.append(f"{np.mean(v):.3f} +- {np.std(v, ddof=1)/np.sqrt(len(v)):.3f}")
        print(f"{name:42s}" + "".join(f"{c:>16s}" for c in cells), flush=True)
        results[name] = per_b
    ref = results["KR-UCT (sharing + head start)"]
    print("\nPaired difference vs KR-UCT on the same seeds (points of recall, mean +- SE):")
    for name, pb in results.items():
        if pb is ref:
            continue
        cells = [f"{100*np.mean(pb[B]-ref[B]):+.1f} +- {100*np.std(pb[B]-ref[B], ddof=1)/np.sqrt(len(TEST)):.1f}" for B in BUDGETS]
        print(f"{name:42s}" + "".join(f"{c:>16s}" for c in cells))
    print(f"\n({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    sys.exit(main())

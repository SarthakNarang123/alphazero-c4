"""Phase-2 ablations: compare 15-iteration runs that each differ from the main run in one setting.

Runs (all evaluated at iteration 15, i.e. after the same number of self-play games):
  main          main run (seed 0)             -> checkpoints/main/iter_0015.pt
  main_seed1    same config, seed 1           -> run-to-run variation
  small         32 ch x 3 blocks (60k params) -> network size
  nonoise       Dirichlet noise eps = 0       -> root exploration noise
The final main checkpoint (iteration 40) is included for reference.

1. Move accuracy on the 1,000 solved positions (raw policy and MCTS 100), with
   95% bootstrap CIs over positions (2,000 resamples).
2. A round robin between the iteration-15 nets (MCTS 50) plus the UCT-500 baseline,
   98 games per pair (49 two-ply openings x both colours); Elo by Bradley-Terry MLE
   with the main run's iteration-15 net anchored at 0, bootstrap 95% CIs.
-> results/ablations.json

    python experiments/eval_ablations.py
"""
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from c4az.evaluate import bootstrap_elo, fit_elo, load_positions, sign  # noqa: E402
from c4az.net import load_net, n_params  # noqa: E402
from elo_ladder import play_pair  # noqa: E402
from eval_accuracy import choose  # noqa: E402

RUNS = {"main": "main/iter_0015.pt", "main_seed1": "main_seed1/iter_0015.pt",
        "small": "small/iter_0015.pt", "nonoise": "nonoise/iter_0015.pt",
        "main_iter40": "main/iter_0040.pt"}


def correctness(chosen, scores):
    """Per-position (optimal, value_preserving) booleans."""
    opt, vp = [], []
    for c, sc in zip(chosen, scores):
        best = max(s for s in sc if s is not None)
        opt.append(sc[c] == best)
        vp.append(sign(sc[c]) == sign(best))
    return np.array(opt, float), np.array(vp, float)


def boot_ci(x, rng, n=2000):
    means = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


if __name__ == "__main__":
    torch.set_num_threads(3)
    positions = load_positions(str(ROOT / "results" / "positions.jsonl"))
    boards = [b for b, _ in positions]
    scores = [s for _, s in positions]
    rng = np.random.default_rng(0)
    out = {"accuracy": {}, "params": {}}
    for name, rel in RUNS.items():
        net, _ = load_net(str(ROOT / "checkpoints" / rel))
        out["params"][name] = n_params(net)
        res = {}
        for sims in (0, 100):
            chosen = []
            for i in range(0, len(boards), 128):
                chosen += choose(net, boards[i:i + 128], sims)
            opt, vp = correctness(chosen, scores)
            res["policy" if sims == 0 else "mcts100"] = {
                "optimal": float(opt.mean()), "optimal_ci95": boot_ci(opt, rng),
                "value_preserving": float(vp.mean()), "value_preserving_ci95": boot_ci(vp, rng)}
        out["accuracy"][name] = res
        print(name, json.dumps(res), flush=True)

    specs = [{"kind": "uct", "name": "uct500", "sims": 500, "seed": 2}]
    for i, name in enumerate(["main", "main_seed1", "small", "nonoise"]):
        specs.append({"kind": "net", "name": name, "path": str(ROOT / "checkpoints" / RUNS[name]),
                      "sims": 50, "seed": 10 + i})
    pairs = [(specs[i], specs[j]) for i in range(len(specs)) for j in range(i + 1, len(specs))]
    games = []
    with mp.get_context("spawn").Pool(3) as pool:
        for res in pool.imap_unordered(play_pair, pairs):
            games += res
            print(f"{res[0][0]} vs {res[0][1]}: {np.mean([g[2] for g in res]):.3f}", flush=True)
    names = [s["name"] for s in specs]
    out["elo"] = fit_elo(names, games, anchor="main")
    out["elo_ci95"] = bootstrap_elo(names, games, anchor="main")
    pair = {}
    for a, b, s in games:
        pair.setdefault(f"{a} vs {b}", []).append(s)
    out["pair_score"] = {k: float(np.mean(v)) for k, v in pair.items()}
    out["elo_note"] = "MCTS 50 sims, 98 games per pair, anchor: main iteration 15 = 0"
    (ROOT / "results" / "ablations.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["elo"], indent=1))

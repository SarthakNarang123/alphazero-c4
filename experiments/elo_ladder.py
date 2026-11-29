"""Elo ladder across checkpoints plus random and pure-MCTS anchors.

Players (sorted weakest-first by construction): random, pure MCTS (UCT with
random rollouts, ``--uct-sims``), then every kept checkpoint of the run
searching with ``--sims`` simulations. Each pair within ``--window`` ladder
steps plays the 49 two-ply openings with both colours (98 games). Ratings are
fit by maximum likelihood (Bradley-Terry), random anchored at 0, with 95%
bootstrap intervals.  -> results/elo_<run>.json

    python experiments/elo_ladder.py --run main
"""
import argparse
import glob
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c4az.evaluate import bootstrap_elo, fit_elo  # noqa: E402
from c4az.players import all_openings, play_games  # noqa: E402


def make_player(spec: dict):
    import torch
    torch.set_num_threads(1)
    from c4az.mcts import rollout_evaluator
    from c4az.net import load_net
    from c4az.players import MCTSPlayer, RandomPlayer
    if spec["kind"] == "random":
        return RandomPlayer(seed=spec["seed"])
    if spec["kind"] == "uct":
        return MCTSPlayer(spec["name"], rollout_evaluator(np.random.default_rng(spec["seed"])),
                          spec["sims"], seed=spec["seed"])
    net, _ = load_net(spec["path"])
    return MCTSPlayer(spec["name"], net.predict, spec["sims"], seed=spec["seed"])


def play_pair(args):
    sa, sb = args
    a, b = make_player(sa), make_player(sb)
    a.name, b.name = sa["name"], sb["name"]
    recs = play_games(a, b, all_openings(2))
    return [(sa["name"], sb["name"], (r.result + 1) / 2) for r in recs]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--uct-sims", type=int, default=500)
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    specs = [{"kind": "random", "name": "random", "seed": 1},
             {"kind": "uct", "name": f"uct{args.uct_sims}", "sims": args.uct_sims, "seed": 2}]
    for ck in sorted(glob.glob(str(ROOT / "checkpoints" / args.run / "iter_*.pt"))):
        it = int(Path(ck).stem.split("_")[1])
        specs.append({"kind": "net", "name": f"iter{it}", "path": ck, "sims": args.sims, "seed": 3 + it})
    pairs = [(specs[i], specs[j]) for i in range(len(specs))
             for j in range(i + 1, min(len(specs), i + 1 + args.window))]
    # the final checkpoint also plays both anchors directly
    for anchor in specs[:2]:
        if (anchor, specs[-1]) not in pairs:
            pairs.append((anchor, specs[-1]))
    print(f"{len(specs)} players, {len(pairs)} pairs", flush=True)

    games = []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for res in pool.imap_unordered(play_pair, pairs):
            games += res
            a, b = res[0][0], res[0][1]
            print(f"{a} vs {b}: {np.mean([g[2] for g in res]):.3f}", flush=True)

    names = [s["name"] for s in specs]
    elo = fit_elo(names, games, anchor="random")
    ci = bootstrap_elo(names, games, anchor="random")
    pair_scores = {}
    for a, b, s in games:
        pair_scores.setdefault(f"{a} vs {b}", []).append(s)
    out = {"sims": args.sims, "uct_sims": args.uct_sims, "games_per_pair": 98,
           "elo": elo, "ci95": ci,
           "pair_score": {k: float(np.mean(v)) for k, v in pair_scores.items()}}
    with open(ROOT / "results" / f"elo_{args.run}.json", "w") as f:
        json.dump(out, f, indent=1)
    for n in names:
        print(f"{n:>10s} {elo[n]:7.0f}  [{ci[n][0]:.0f}, {ci[n][1]:.0f}]")

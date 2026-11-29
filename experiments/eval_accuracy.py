"""Solver move accuracy on the held-out position set.

1. Every kept checkpoint of a run, with the raw policy (0 sims) and with
   MCTS at ``--sims`` simulations  -> results/accuracy_<run>.json
2. The final checkpoint at several test-time simulation budgets
   -> results/accuracy_vs_sims_<run>.json

    python experiments/eval_accuracy.py --run main
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c4az.evaluate import load_positions, move_accuracy  # noqa: E402
from c4az.mcts import MCTS  # noqa: E402
from c4az.net import load_net  # noqa: E402


def choose(net, boards, sims: int, seed: int = 0) -> list[int]:
    if sims == 0:
        p, _ = net.predict(boards)
        return [int(np.argmax(r)) for r in p]
    visits = MCTS(net.predict, n_sims=sims, rng=np.random.default_rng(seed)).search(boards)
    return [int(np.argmax(v)) for v in visits]


def accuracy(net, positions, sims: int) -> dict:
    boards = [b for b, _ in positions]
    scores = [s for _, s in positions]
    chosen = []
    for i in range(0, len(boards), 128):  # batches of 128 trees
        chosen += choose(net, boards[i:i + 128], sims)
    return move_accuracy(chosen, scores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--sims", type=int, default=100)
    ap.add_argument("--sims-list", default="0,10,25,50,100,200,400,800")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    positions = load_positions(str(ROOT / "results" / "positions.jsonl"))
    ckpts = sorted(glob.glob(str(ROOT / "checkpoints" / args.run / "iter_*.pt")))
    rows = []
    for ck in ckpts:
        net, meta = load_net(ck)
        it = meta["iteration"]
        row = {"iteration": it, "policy": accuracy(net, positions, 0),
               f"mcts{args.sims}": accuracy(net, positions, args.sims)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(ROOT / "results" / f"accuracy_{args.run}.json", "w") as f:
        json.dump({"n_positions": len(positions), "sims": args.sims, "rows": rows}, f, indent=1)

    net, meta = load_net(ckpts[-1])
    rows = []
    for s in [int(x) for x in args.sims_list.split(",")]:
        rows.append({"sims": s, **accuracy(net, positions, s)})
        print(json.dumps(rows[-1]), flush=True)
    with open(ROOT / "results" / f"accuracy_vs_sims_{args.run}.json", "w") as f:
        json.dump({"checkpoint": os.path.basename(ckpts[-1]), "iteration": meta["iteration"],
                   "rows": rows}, f, indent=1)

"""Build the held-out test set of solved positions -> results/positions.jsonl.

Positions come from *uniformly random* play (never from self-play, so they are
held out from training by construction), at 10..32 plies, keeping only
"non-trivial" positions where the legal moves do not all have the same exact
score. Each line stores the move sequence (0-based columns) and the exact
solver score of every column (null = full column).

    python experiments/make_positions.py --n 1000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c4az.board import Board  # noqa: E402
from c4az.solver import Solver  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--min-ply", type=int, default=10)
    ap.add_argument("--max-ply", type=int, default=32)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--out", default=str(ROOT / "results" / "positions.jsonl"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    solver = Solver()
    seen = set()
    out = Path(args.out)
    done = sum(1 for _ in open(out)) if out.exists() else 0  # resume support
    t0 = time.time()
    with open(out, "a") as f:
        made = 0
        while made < args.n:
            target = int(rng.integers(args.min_ply, args.max_ply + 1))
            b, seq = Board(), []
            ok = True
            while len(seq) < target:
                c = int(rng.choice(b.legal_moves()))
                if b.is_winning_move(c):
                    ok = False
                    break
                b, seq = b.play(c), seq + [c]
            if not ok or b.key in seen or b.is_full():
                continue
            seen.add(b.key)
            # skip positions where the side to move wins immediately (trivial)
            if any(b.is_winning_move(c) for c in b.legal_moves()):
                continue
            scores = solver.analyze(b)
            legal = [s for s in scores if s is not None]
            if len(set(legal)) == 1:
                continue
            made += 1
            if made <= done:  # regenerate deterministically up to resume point
                continue
            f.write(json.dumps({"moves": seq, "ply": len(seq), "scores": scores}) + "\n")
            f.flush()
            if made % 50 == 0:
                print(f"{made} positions, {time.time() - t0:.0f}s", flush=True)

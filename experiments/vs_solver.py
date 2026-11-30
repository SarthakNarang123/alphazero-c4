"""Games against the perfect solver.

(a) From the empty board, agent as first and as second player. Connect Four
    is a first-player win (Allis 1988; Allen 1989), so a perfect first player
    beats the solver, and as second player the best possible is to lose as
    late as possible (the solver wins with its 21st stone, the last cell).
(b) From ``--n-openings`` random 8-ply openings, both colours. For each game
    we record the game-theoretic value of the start position for the agent
    and whether the agent achieved it ("held value").

The solver plays a move with the best exact score (random tie-break). Solver
analyses are cached in checkpoints/solver_cache.json so reruns are cheap.
-> results/vs_solver_<run>.json

    python experiments/vs_solver.py --ckpt checkpoints/main/latest.pt --sims 200
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c4az.board import Board  # noqa: E402
from c4az.mcts import MCTS  # noqa: E402
from c4az.net import load_net  # noqa: E402
from c4az.solver import Solver  # noqa: E402

CACHE = ROOT / "checkpoints" / "solver_cache.json"


class CachedSolver:
    def __init__(self) -> None:
        self.s = Solver()
        self.cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    def analyze(self, b: Board) -> list:
        k = str(b.key)
        if k not in self.cache:
            t = time.time()
            self.cache[k] = self.s.analyze(b)
            CACHE.write_text(json.dumps(self.cache))
            print(f"  solved ply {b.moves} in {time.time() - t:.0f}s", flush=True)
        return self.cache[k]

    def value(self, b: Board) -> int:
        return max(x for x in self.analyze(b) if x is not None)


def play(agent_first: bool, opening: list[int], net, sims: int, solver: CachedSolver,
         rng: np.random.Generator) -> dict:
    b = Board.from_moves(opening, one_based=False)
    agent_to_move = (b.moves % 2 == 0) == agent_first
    value_for_agent = solver.value(b) * (1 if agent_to_move else -1)
    mcts = MCTS(net.predict, n_sims=sims, rng=rng)
    moves = list(opening)
    while True:
        agent_to_move = (b.moves % 2 == 0) == agent_first
        if agent_to_move:
            c = int(np.argmax(mcts.search([b])[0]))
        else:
            sc = solver.analyze(b)
            best = max(x for x in sc if x is not None)
            c = int(rng.choice([i for i, x in enumerate(sc) if x == best]))
        moves.append(c)
        if b.is_winning_move(c):
            result = 1 if agent_to_move else -1
            break
        b = b.play(c)
        if b.is_full():
            result = 0
            break
    theo = int(np.sign(value_for_agent))
    return {"opening": opening, "agent_first": agent_first, "theoretical": theo,
            "theoretical_score": value_for_agent, "result": result,
            "held_value": result >= theo, "plies": len(moves), "moves": moves}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints" / "main" / "latest.pt"))
    ap.add_argument("--run", default="main")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--n-openings", type=int, default=20)
    ap.add_argument("--opening-plies", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    torch.set_num_threads(1)

    net, meta = load_net(args.ckpt)
    solver = CachedSolver()
    rng = np.random.default_rng(args.seed)

    openings = [[]]
    while len(openings) < args.n_openings + 1:
        b, seq = Board(), []
        while len(seq) < args.opening_plies:
            c = int(rng.choice(b.legal_moves()))
            if b.is_winning_move(c):
                break
            b, seq = b.play(c), seq + [c]
        if len(seq) == args.opening_plies and seq not in openings:
            openings.append(seq)

    games = []
    for op in openings:
        for first in (True, False):
            g = play(first, op, net, args.sims, solver, rng)
            games.append(g)
            print(json.dumps({k: g[k] for k in ("opening", "agent_first", "theoretical", "result", "plies")}),
                  flush=True)

    rest = games[2:]
    out = {"checkpoint": args.ckpt.replace(str(ROOT), "").lstrip("\\/"), "iteration": meta.get("iteration"),
           "sims": args.sims, "empty_board": games[:2],
           "openings": {"n_games": len(rest), "opening_plies": args.opening_plies,
                        "held_value_rate": float(np.mean([g["held_value"] for g in rest])),
                        "by_theoretical": {str(t): {"n": sum(g["theoretical"] == t for g in rest),
                                                    "held": sum(g["held_value"] for g in rest if g["theoretical"] == t)}
                                           for t in (-1, 0, 1)}},
           "games": rest}
    with open(ROOT / "results" / f"vs_solver_{args.run}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["openings"], indent=1))

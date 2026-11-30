"""Where and why the final agent goes wrong.  -> results/failure_analysis.json

1. Move accuracy (MCTS 100 and raw policy) on the solved test set, split by
   game phase (ply buckets) and by the position's game-theoretic value.
2. Value-head calibration: sign agreement between the network's value v(s)
   and the solver's exact result, by phase; mean |v| for won/drawn/lost.
3. Games vs the solver from 8-ply openings (results/vs_solver_main.json):
   the ply of the agent's first value-losing move, and how many plies before
   the end of the game that was. Solver analyses come from the cache written
   by vs_solver.py, solving any missing ones.
4. Empty-board games: whether the agent's first move as first player was the
   (only) winning centre column (from the cached empty-board analysis).

    python experiments/failure_analysis.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from c4az.board import Board  # noqa: E402
from c4az.evaluate import load_positions, sign  # noqa: E402
from c4az.net import load_net  # noqa: E402
from eval_accuracy import choose  # noqa: E402
from vs_solver import CachedSolver  # noqa: E402

BUCKETS = [(10, 13), (14, 17), (18, 23), (24, 32)]


def bucket(ply):
    for lo, hi in BUCKETS:
        if lo <= ply <= hi:
            return f"{lo}-{hi}"
    raise ValueError(ply)


if __name__ == "__main__":
    torch.set_num_threads(3)
    net, meta = load_net(str(ROOT / "checkpoints" / "main" / "iter_0040.pt"))
    positions = load_positions(str(ROOT / "results" / "positions.jsonl"))
    boards = [b for b, _ in positions]
    scores = [s for _, s in positions]
    best = [max(x for x in s if x is not None) for s in scores]

    chosen = {}
    for sims in (0, 100):
        c = []
        for i in range(0, len(boards), 128):
            c += choose(net, boards[i:i + 128], sims)
        chosen[sims] = c
    _, values = net.predict(boards)

    def table(key_fn):
        groups = {}
        for i, b in enumerate(boards):
            g = groups.setdefault(key_fn(i, b), {"n": 0, "vp_policy": 0, "vp_mcts100": 0,
                                                 "opt_mcts100": 0, "value_sign_ok": 0})
            g["n"] += 1
            g["vp_policy"] += sign(scores[i][chosen[0][i]]) == sign(best[i])
            g["vp_mcts100"] += sign(scores[i][chosen[100][i]]) == sign(best[i])
            g["opt_mcts100"] += scores[i][chosen[100][i]] == best[i]
            # value head: predicted sign with a +-0.33 dead zone for "draw"
            v = values[i]
            pred = 1 if v > 1 / 3 else -1 if v < -1 / 3 else 0
            g["value_sign_ok"] += pred == sign(best[i])
        return {k: {kk: (vv / g["n"] if kk != "n" else vv) for kk, vv in g.items()}
                for k, g in sorted(groups.items())}

    out = {"checkpoint_iteration": meta["iteration"],
           "by_phase": table(lambda i, b: bucket(b.moves)),
           "by_value": table(lambda i, b: {1: "win", 0: "draw", -1: "loss"}[sign(best[i])]),
           "mean_abs_value": {lab: float(np.mean([abs(values[i]) for i in range(len(boards))
                                                  if sign(best[i]) == s]))
                              for lab, s in (("win", 1), ("draw", 0), ("loss", -1))}}

    # ---- games vs solver: first value-losing agent move
    vs = json.loads((ROOT / "results" / "vs_solver_main.json").read_text())
    solver = CachedSolver()
    first_err = []
    for g in vs["games"]:
        b = Board()
        opening = len(g["opening"])
        err = None
        for ply, c in enumerate(g["moves"]):
            agent_to_move = (ply % 2 == 0) == g["agent_first"]
            if ply >= opening and agent_to_move:
                sc = solver.analyze(b)
                bst = max(x for x in sc if x is not None)
                if sign(sc[c]) < sign(bst):
                    err = ply
                    break
            if b.is_winning_move(c):
                break
            b = b.play(c)
        first_err.append({"opening": g["opening"], "agent_first": g["agent_first"],
                          "theoretical": g["theoretical"], "result": g["result"],
                          "plies": g["plies"], "first_value_losing_ply": err})
    errs = [e for e in first_err if e["first_value_losing_ply"] is not None]
    out["vs_solver_openings"] = {
        "games": first_err,
        "n_games_with_error": len(errs),
        "mean_first_error_ply": float(np.mean([e["first_value_losing_ply"] for e in errs])) if errs else None,
        "mean_plies_from_error_to_end": float(np.mean([e["plies"] - e["first_value_losing_ply"] for e in errs]))
        if errs else None}
    empty = solver.cache["0"]
    g0 = vs["empty_board"][0]
    out["empty_board_first_move"] = {"agent_played_col_1based": g0["moves"][0] + 1,
                                     "score_of_that_move": empty[g0["moves"][0]],
                                     "winning_columns_1based": [i + 1 for i, s in enumerate(empty) if s > 0]}
    (ROOT / "results" / "failure_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "vs_solver_openings"}, indent=1))
    print(json.dumps({k: v for k, v in out["vs_solver_openings"].items() if k != "games"}, indent=1))

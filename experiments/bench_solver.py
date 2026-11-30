"""Solver cost by game phase  -> results/solver_bench.json

Times one strong `analyze` (all seven moves) per position on up to 40 positions
per phase bucket of the held-out set, with the transposition table cleared before
each position (cold cache). Also records the empty-board analysis time, which
was measured once by experiments/vs_solver.py and printed to its log
(checkpoints/vs_solver_stdout.log, line "solved ply 0 in ...s").

    python experiments/bench_solver.py
"""
import json
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from c4az.evaluate import load_positions  # noqa: E402
from c4az.solver import Solver  # noqa: E402

BUCKETS = [(10, 13), (14, 17), (18, 23), (24, 32)]

if __name__ == "__main__":
    positions = load_positions(str(ROOT / "results" / "positions.jsonl"))
    solver = Solver()
    solver.solve(positions[0][0])  # JIT warm-up, not timed
    out = {"by_phase": {}}
    for lo, hi in BUCKETS:
        sel = [b for b, _ in positions if lo <= b.moves <= hi][:40]
        times, nodes = [], []
        for b in sel:
            solver.reset()
            t = time.perf_counter()
            solver.analyze(b)
            times.append(time.perf_counter() - t)
            nodes.append(solver.nodes)
        out["by_phase"][f"{lo}-{hi}"] = {
            "n": len(sel), "median_s": statistics.median(times), "max_s": max(times),
            "nodes_per_s": sum(nodes) / sum(times)}
        print(lo, hi, out["by_phase"][f"{lo}-{hi}"], flush=True)
    log = (ROOT / "checkpoints" / "vs_solver_stdout.log").read_text()
    m = re.search(r"solved ply 0 in (\d+)s", log)
    out["empty_board_seconds"] = int(m.group(1)) if m else None
    out["empty_board_note"] = "first analyze() of the empty board in vs_solver.py (shared CPU)"
    (ROOT / "results" / "solver_bench.json").write_text(json.dumps(out, indent=1))

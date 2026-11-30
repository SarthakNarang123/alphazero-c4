"""Export the solver's analysis of the empty board -> results/solver_empty_board.json.

The analysis itself (7 strong solves, one per first move) is computed and
cached by experiments/vs_solver.py (checkpoints/solver_cache.json), because
it is needed there anyway; this script copies it out. Known result: only the
centre column wins for the first player (Allis 1988; Allen 1989).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cache = json.loads((ROOT / "checkpoints" / "solver_cache.json").read_text())
scores = cache["0"]  # Board().key == 0
out = {"column_scores_1_to_7": scores,
       "meaning": "exact score for the first player after playing each column; +1 = win with the last stone"}
(ROOT / "results" / "solver_empty_board.json").write_text(json.dumps(out, indent=1))
print(out)

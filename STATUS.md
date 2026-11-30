# STATUS: alphazero-c4 (end of phase 2, 2026-11-30)

Repo: https://github.com/SarthakNarang123/alphazero-c4
Report: `report/alphazero-c4-report.pdf` (26 pages) · One-pager: `onepager/alphazero-c4-onepager.pdf`

## What works
- Bitboard engine, perfect solver (numba negamax, alpha-beta, TT, null-window, move ordering),
  batched PUCT MCTS with Dirichlet noise, ResNet policy/value net, multiprocess self-play,
  resumable training loop, arena, Elo fitting with bootstrap CIs, solver move accuracy.
- 79 pytest tests pass (`python -m pytest -q`). The solver matches unpruned minimax exactly,
  and its empty-board analysis is `[-2,-1,0,1,0,-1,-2]` (the known result).
- The report and one-pager read every number from `results/*.json` at compile time.

## Headline results (main run: 64ch x 5 blocks, 40 iterations, 7,680 games, ~3.4 h compute)
- Held-out move accuracy (1,000 solved random-play positions), final net + MCTS 100:
  90.7% value-preserving, 71.2% exactly optimal. The untrained net + same search gets 78.7%,
  and the raw policy 81.7%. -> `results/accuracy_main.json`
- Test-time search, 0 to 800 sims: 81.7% to 92.2%. -> `results/accuracy_vs_sims_main.json`
- Elo (random = 0, MCTS 50): iter40 1114 [994, 1263] vs pure-MCTS UCT-500 918 [802, 1059];
  64.3% head-to-head. -> `results/elo_main.json`
- vs perfect solver: 8/19 won starts converted, 0/2 drawn starts held (8-ply openings); lost
  from the empty board as first (34 plies) and second (37 plies). -> `results/vs_solver_main.json`

## Phase 2 additions
- Ablations, 15 iterations each, compared with main iteration 15 (`results/ablations.json`,
  `results/ablations.png`, about 2.3 h of compute):
  - The seed-1 replicate differs from main by 2.3 points of MCTS accuracy and +10 Elo, which
    is as large as any ablation effect.
  - Small net (60k params): raw policy 73.7% vs 77.2%, but with search it's level (86.7% vs
    86.3%, −1 Elo) at about ⅓ of the wall-clock.
  - No Dirichlet noise: no measurable effect (86.4%, +21 [−20, 61] Elo). The temperature
    sampling probably already provides exploration.
- Failure analysis (`results/failure_analysis.json`): the first value-losing move comes at ply
  ~16, about 20 plies before the loss (long-horizon errors). The value head's sign agreement is
  70% on won and 29% on drawn positions.
- Solver benchmark (`results/solver_bench.json`): ~1.2-1.8 M nodes/s; median analyze 0.9 s at
  plies 10-13, down to 0.3 ms at plies 24-32; the empty board took 6.7 h.
- **Correction:** phase 1 said "~4.4 h, one stalled iteration". The log shows two stalled
  iterations (33 and 39), so the real compute is ~3.4 h. README, STATUS and notes are fixed.

## Left for phase 3 / future
- Longer training or more seeds; a harder test set (positions from strong play); a solver
  opening book; tree reuse / faster MCTS core.
- Proposed template tweak: none.

## Notes
- The first 10 commits carry `Co-Authored-By` trailers from before the no-trailer rule. Per
  CONVENTIONS.md the orchestrator strips them at the very end, with the owner's go-ahead.
- `checkpoints/` (nets, replay buffers, solver cache) is gitignored and stays local.

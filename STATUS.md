# STATUS: alphazero-c4 (end of phase 1, 2026-11-30)

Repo: https://github.com/SarthakNarang123/alphazero-c4

## What works
- Bitboard engine, perfect solver (numba negamax, alpha-beta, TT, null-window, move ordering),
  batched PUCT MCTS with Dirichlet noise, ResNet policy/value net, multiprocess self-play,
  resumable training loop, arena, Elo fitting with bootstrap CIs, solver move accuracy.
- 79 pytest tests pass (`python -m pytest -q`). The solver matches unpruned minimax exactly,
  and its empty-board analysis is `[-2,-1,0,1,0,-1,-2]` (the known result).

## Headline results (main run: 64ch x 5 blocks, 40 iterations, 7,680 games, ~3.4 h compute)
- Held-out move accuracy (1,000 solved random-play positions), final net + MCTS 100:
  90.7% value-preserving, 71.2% exactly optimal. The untrained net + same search gets 78.7%,
  and the raw policy 81.7%. -> `results/accuracy_main.json`, `results/accuracy_main.png`
- Test-time search sweep, 0 to 800 sims: 81.7% to 92.2% value-preserving.
  -> `results/accuracy_vs_sims_main.json`, `.png`
- Elo (random = 0, MCTS 50 sims): iter40 1114 [994, 1263] vs pure-MCTS UCT-500 918 [802, 1059];
  64.3% head-to-head. -> `results/elo_main.json`, `results/elo_main.png`
- vs perfect solver: 8/19 won starts converted, 0/2 drawn starts held (8-ply openings); lost
  from the empty board as first (34 plies) and second (37 plies). -> `results/vs_solver_main.json`

## Left for phase 2
- Ablations not yet run: Dirichlet noise on/off (needs a second training run), net size
  (`experiments/train_main.py --small` is ready), c_puct, temperature schedule.
- Longer / larger training; tree reuse; a harder test set (positions from strong play,
  e.g. solver-vs-agent games) so the untrained-net baseline isn't as high.
- Seeds / repeated runs for error bars on training curves; Elo CIs exist already.
- An opening book for the solver: early-position solves take hours on this CPU.
- Technical report and one-pager.

## Notes
- The first 10 commits carry `Co-Authored-By` trailers (made before the no-trailer rule).
  A history rewrite is **on hold until the owner confirms**. It was briefly done locally, then
  reverted before any push. Later commits have no trailers.
- `checkpoints/` (nets, replay buffer, solver cache) is gitignored and stays local.

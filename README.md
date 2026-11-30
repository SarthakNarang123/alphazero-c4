# alphazero-c4

An AlphaZero-style Connect Four agent trained from scratch on a laptop CPU (no GPU),
measured against a **perfect solver** that I also wrote.

**Technical report (26 pp):** [`report/alphazero-c4-report.pdf`](report/alphazero-c4-report.pdf) · **One-pager:** [`onepager/alphazero-c4-onepager.pdf`](onepager/alphazero-c4-onepager.pdf)

- **Engine**: 64-bit bitboard (Pascal Pons' layout), tested against a naive grid implementation.
- **Perfect solver**: negamax + alpha-beta, transposition table, null-window search, threat-based
  move ordering (after Pons' tutorial), compiled with numba. Exact agreement with an unpruned
  minimax on random late positions, and the empty board solves to a first-player win, the known
  result (Allis 1988; Allen 1989).
- **Agent**: PUCT MCTS with Dirichlet root noise and a temperature schedule. A small residual
  policy/value net (64 channels × 5 blocks, 375k parameters). Self-play → replay buffer → training,
  with batched leaf evaluation across 64 concurrent games per worker and 3 worker processes.
  Training checkpoints every iteration and resumes after interruption.

## Results (main run, 40 iterations, 7,680 self-play games, ~3.4 h of compute on 3 worker processes; 5.3 h wall-clock including two iterations stalled by laptop sleep)

All numbers below are produced by scripts in `experiments/` and stored in `results/`.

| Metric (final checkpoint, iteration 40) | Value | Source |
|---|---|---|
| Value-preserving move rate, MCTS 100 sims | **90.7%** | `results/accuracy_main.json` |
| Exactly-optimal move rate, MCTS 100 sims | 71.2% | same |
| Value-preserving, raw policy (no search) | 81.7% | same |
| Same search on the *untrained* net (iteration 0), value-preserving | 78.7% | same |
| Value-preserving, MCTS 800 sims | 92.2% | `results/accuracy_vs_sims_main.json` |
| Elo vs random (MCTS 50 sims), 95% bootstrap CI | 1114 [994, 1263] | `results/elo_main.json` |
| Pure MCTS (UCT, 500 random rollouts) on the same scale | 918 [802, 1059] | same |
| Head-to-head score vs UCT-500 (98 games) | 64.3% | same |
| vs perfect solver from 8-ply openings (MCTS 200): theoretically won starts converted | 8 / 19 | `results/vs_solver_main.json` |
| vs perfect solver from 8-ply openings: theoretically drawn starts held | 0 / 2 | same |
| vs perfect solver from the empty board, agent first / second | lost in 34 / 37 plies | same |

*Value-preserving* means the move keeps the game-theoretic result (win/draw/loss) of the
position. *Exactly optimal* means it also has the best exact solver score (fastest win or
slowest loss). The test set is 1,000 positions reached by **uniformly random play** (10-32
plies, positions with a trivial immediate win removed, and only positions where moves differ in
value). Training never sees it. Random-play positions are often lopsided, so this set is easier
than positions from strong play. That is why the untrained net with search already scores 78.7%.

![Elo ladder](results/elo_main.png)
![Accuracy](results/accuracy_main.png)
![Test-time search](results/accuracy_vs_sims_main.png)

### Honest assessment

Against the perfect solver the agent is clearly beaten. Connect Four is a first-player win, but
moving first from the empty board the agent lost in 34 plies. Moving second it lost in 37 plies
(perfect defence lasts until ply 41). From 40 random 8-ply openings (20 openings × both
colours) it converted only 8 of 19 theoretically won starts and held 0 of 2 drawn ones.
(Theoretically lost starts are always "held", so I don't count them as successes.)


The agent clearly learns. Elo rises steadily over training, and it passes the pure-MCTS
baseline (with 10× fewer simulations) around iteration 25. Gains are flattening by iteration
40, and the agent is **far from perfect play**: with 100 simulations it still loses the
theoretical value in about 9% of test positions. Test-time search helps monotonically, from
81.7% with the raw policy to 92.2% at 800 simulations.

### Ablations (15 iterations each, `results/ablations.json`)

| Run at iteration 15 | Policy value-pres. | MCTS-100 value-pres. [95% CI] | Elo vs main [95% CI] |
|---|---|---|---|
| main, seed 0 | 77.2% | 86.3% [84.1, 88.4] | 0 (anchor) |
| main, seed 1 (replicate) | 77.2% | 88.6% [86.6, 90.6] | +10 [−31, 45] |
| small net, 32ch × 3 blocks (6× fewer params) | 73.7% | 86.7% [84.4, 88.7] | −1 [−40, 35] |
| no Dirichlet noise | 77.0% | 86.4% [84.4, 88.4] | +21 [−20, 61] |
| main, iteration 40 | 81.7% | 90.7% [88.9, 92.5] | n/a |

The seed replicate differs from the main run by as much as any ablation. Shrinking the network
weakens only the raw policy (search makes up for it, at about ⅓ of the training time).
Removing root noise has no measurable effect, probably because sampling the first 10 plies by
temperature already provides exploration. Training longer helps more than either setting.

![Ablations](results/ablations.png)

### Why it still loses to perfect play (`results/failure_analysis.json`)

In 13 of the 40 opening games against the solver the agent made a value-losing move, on average
at ply 16, and the game then lasted ~20 more plies: the mistakes are long-horizon, beyond
what 200 simulations see. The value head, trained on self-play outcomes rather than exact values,
matches the solver's win/draw/loss sign in only 70% of won and 29% of drawn test positions.

## How to run

```powershell
python -m pytest -q                                # 79 tests (engine, solver, MCTS, self-play, Elo)
python experiments/make_positions.py --n 1000       # solved held-out positions (~20 min)
python experiments/train_main.py --iterations 40    # self-play training, resumable (~4-5 h)
python experiments/eval_accuracy.py --run main      # move accuracy per checkpoint and per sims
python experiments/elo_ladder.py --run main         # Elo ladder (3 processes)
python experiments/vs_solver.py --sims 200          # games vs the perfect solver
bash experiments/run_ablations.sh                   # 3 ablation runs, 15 iterations each (~2.5 h)
python experiments/eval_ablations.py                # results/ablations.json
python experiments/failure_analysis.py              # results/failure_analysis.json
python experiments/bench_solver.py                  # results/solver_bench.json
python experiments/plots.py                         # figures
```

Report and one-pager (Typst, compiled from this folder with the portfolio folder as root):

```powershell
..\_tools\.venv\Scripts\python -c "import typst; typst.compile('report/report.typ', output='report/alphazero-c4-report.pdf', root='..')"
..\_tools\.venv\Scripts\python -c "import typst; typst.compile('onepager/onepager.typ', output='onepager/alphazero-c4-onepager.pdf', root='..')"
```

Requirements: Python 3.12, `pip install -r requirements.txt` (torch CPU, numpy, numba, scipy, matplotlib, pytest).

## Repository map

```
src/c4az/board.py      bitboard engine (Python ints)
src/c4az/solver.py     perfect solver (numba): negamax, alpha-beta, TT, null-window, move ordering
src/c4az/net.py        ResNet policy/value network + board encoding
src/c4az/mcts.py       batched PUCT MCTS, Dirichlet noise; pure-MCTS rollout evaluator
src/c4az/selfplay.py   concurrent self-play games -> (board, pi, z) examples
src/c4az/train.py      replay buffer, training loop, checkpoint/resume, worker processes
src/c4az/players.py    batched players (random, MCTS, policy, solver) and the arena
src/c4az/evaluate.py   Bradley-Terry Elo fit with bootstrap CIs, solver move accuracy
experiments/           every script that produces a number in results/
results/               json/jsonl outputs and figures
docs/notes.md          lab notebook: decisions, bugs found, dead ends
```

## References

- D. Silver et al., "A general reinforcement learning algorithm that masters chess, shogi, and Go
  through self-play," *Science* 362 (2018). (AlphaZero)
- J. D. Allen, "A note on the computer solution of Connect-Four" (1989); L. V. Allis, "A
  knowledge-based approach of Connect-Four," M.Sc. thesis, Vrije Universiteit Amsterdam (1988).
- P. Pons, "Solving Connect 4: how to build a perfect AI," http://blog.gamesolver.org/ (solver design).

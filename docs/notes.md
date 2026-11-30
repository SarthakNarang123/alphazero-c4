# Lab notebook: alphazero-c4

## 2026-11-29: engine and solver

- **Bitboard layout**: Pascal Pons' layout (7 bits per column, one sentinel bit on top),
  stored as `(position = stones of player to move, mask = all stones)`. Writing everything
  from the mover's side means no colour branches anywhere. Tested against a naive 2-D grid
  scan on 20 random games (four-in-a-row detection, threat cells, both players).
- **Solver in numba, not C**: gcc is available, but numba keeps the whole project in one
  language and the solver is still about 1M nodes/s under load. It's slower than Pons' C++,
  but fast enough for positions with 8 or more plies.
- **Bug found: floor vs truncating division.** Pons' C++ writes `-(W*H - moves)/2`, which
  truncates toward zero. In Python (and numba), `-(x) // 2` floors, so odd `x` gave a bound
  1 too low (e.g. -6 instead of -5). The brute-force comparison test caught it on 4 of 40
  positions. Fix: `-((W*H - moves) // 2)`. Lesson: porting integer arithmetic between
  languages needs a reference implementation, not just "it runs".
- **Solver verification**: (1) exact agreement with an unpruned minimax on 40 random
  31-ply positions; (2) weak-solve sign agreement; (3) the empty board solves to +1 (first
  player wins). The +1 matches the known result (Allis 1988; Allen 1989). That empty-board
  run was done **before** the division fix, so treat it as a smoke test. Timings under heavy
  CPU contention (other jobs running): empty board strong-solve was about 13 min, positions
  after 1 or 2 plies about 1.5 min each, and positions at 8+ plies take seconds. That is why
  the "vs solver" games use 8-ply openings plus only 2 games from the empty board.
- **Weak solve caveat**: `solve(weak=True)` returns an exact score (not ±1) when the mover
  can win immediately, so only its sign is meaningful. The test checks the sign.

## 2026-11-29: AlphaZero pieces

- **Batched MCTS** instead of virtual loss: each round descends every concurrent tree once
  and evaluates all leaves in one forward pass. One leaf per tree per round means no
  virtual loss is needed. With 64 games per worker the network batch is about 64.
- **Benchmark** (1 thread, under load): the 64ch x 5-block net (375k params) takes about
  67 ms per batch of 64 positions, and 32ch x 3 blocks (60k params) about 15 ms.
  Self-play with 50 sims ran at about 650 leaf evaluations/s per process, and the network
  dominates the cost.
- **FPU = 0** for unvisited edges and `sqrt(1 + N)` in the PUCT term, so the prior picks
  the first visit. No tree reuse between moves (kept simple; costs some compute).
- **Root noise** Dir(1.0) with eps 0.25. Alpha 1.0 is roughly 10 / (7 legal moves),
  following AlphaZero's scaling of alpha with branching factor.
- **Temperature**: sample proportionally to visits for the first 10 plies, argmax after.
- **Augmentation**: random left-right mirror at sample time (Connect Four is symmetric).
- **Held-out test set**: positions from *uniformly random* play at 10-32 plies, keeping
  only positions where moves differ in exact score and the mover has no immediate win.
  They never come from self-play. A caveat: random-play positions are often lopsided, so
  this test set is easier than positions from strong play.

## 2026-11-30: post-fix empty-board check, solver cost

- After the division fix, the solver's analysis of the empty board (computed inside
  `vs_solver.py`) is `[-2, -1, 0, 1, 0, -1, -2]` for columns 1-7: only the centre wins, and
  columns 3 and 5 draw. That matches the known result. It took **6.7 h** (24,157 s) with
  other jobs saturating the CPU. Pons' C++ solver is much faster, partly because he uses
  an opening book; ours has none.
- Training wall-clock: 40 iterations took 5.3 h, but iterations 33 and 39 took 3,094 s and
  3,730 s instead of the usual ~310 s (probably the laptop slept). Excluding both, it's about
  3.4 h. **Correction (phase 2):** in phase 1 I spotted only iteration 39 and wrote "≈4.4 h" in
  the README and STATUS; the phase-2 report recomputes this from the log and the docs are fixed.
- Move accuracy flattens after ~iteration 25 (raw policy ~81%, MCTS-100 ~90% value-preserving).
  An untrained net with 100 sims already gets 78.7%, because random-play test positions are
  often decided by short tactics that search alone finds.

## 2026-11-30: phase 2 (ablations, report)

- Ablations run 15 iterations each (small 32×3 net, no Dirichlet noise, a seed-1 replicate of
  main), about 2.3 h of compute in total. The replicate was the most informative run: two
  identical configs differ by 2.3 points of MCTS accuracy and 10 Elo, the same size as the
  ablation effects, so none of the ablations is distinguishable from seed noise except the
  small net's weaker raw policy.
- No-noise has a much lower policy loss (1.26 vs 1.53 at iteration 15), but that's because the
  targets are sharper, not because it plays better. That's a good example of training loss not
  being a strength metric.
- Failure analysis: the value head is the weak spot (29% sign agreement on drawn positions),
  and the decisive errors come ~20 plies before the loss.
- The report and one-pager read numbers straight from `results/*.json` using Typst's `json()`.
  Typst gotchas: `json.decode` was removed (use `json(bytes(..))`); a `#let log` shadows the
  math `log` operator; a figure whose body contains raw text is auto-labelled "Listing" unless
  `kind: image` is set.

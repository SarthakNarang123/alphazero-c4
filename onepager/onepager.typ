// One-pager for alphazero-c4. Compile from the repo root:
//   ..\_tools\.venv\Scripts\python -c "import typst; typst.compile('onepager/onepager.typ', output='onepager/alphazero-c4-onepager.pdf', root='..')"
// Every number below is read from results/*.json at compile time.
#import "../../_templates/onepager.typ": *

#let acc = json("../results/accuracy_main.json")
#let sims = json("../results/accuracy_vs_sims_main.json")
#let elo = json("../results/elo_main.json")
#let vs = json("../results/vs_solver_main.json")
#let abl = json("../results/ablations.json")
#let empty = json("../results/solver_empty_board.json")
#let fa = json("../results/failure_analysis.json")
#let fmt1(x) = { let s = str(calc.round(x, digits: 1)); if not s.contains(".") { s += ".0" }; s }
#let pct(x) = fmt1(100 * x) + "%"
#let rnd(x) = str(int(calc.round(x)))
#let last = acc.rows.last()
#let first = acc.rows.first()
#let srow(s) = sims.rows.filter(r => r.sims == s).first()
#let won = vs.openings.by_theoretical.at("1")
#let tlog = read("../results/train_log_main.jsonl").split("
").filter(l => l.trim() != "").map(l => json(bytes(l)))
#let hours = tlog.filter(r => r.t_total < 2000).map(r => r.t_total).sum() / 3600

#show: onepager.with(
  name: "alphazero-c4",
  subtitle: "Self-Play RL for Connect Four, Checked Against a Perfect Solver",
  role: "Solo project",
  focus: ("Reinforcement learning", "Monte Carlo tree search", "Game-tree search", "Evaluation with CIs", "Performance engineering"),
  tools: ("Python", "PyTorch", "NumPy", "numba", "SciPy", "multiprocessing", "pytest", "Typst"),
  repo: "https://github.com/SarthakNarang123/alphazero-c4",
)

#columns(2, gutter: 14pt)[
  #op-section("Concept")[
    AlphaZero learns a game from self-play alone: a network proposes moves and evaluates
    positions, tree search turns those guesses into stronger moves, and the search results
    become the next training targets. I rebuilt the full loop for Connect Four and trained it
    on a laptop CPU in a few hours. Connect Four is *solved*, so I also wrote a perfect solver
    and use it as exact ground truth. That gives a direct count of how often the agent
    plays a correct move, not just a comparison with itself.
  ]

  #op-section("Technical approach")[
    A 64-bit bitboard engine (Pons' layout) uses shift-and-AND win detection. The solver is
    negamax with alpha-beta, a CRT-collision-free transposition table, iterative null-window
    search and threat-ordered moves, compiled with numba. Batched PUCT MCTS runs 64 games in
    lock-step per worker so leaves are evaluated in one forward pass. A 375k-parameter ResNet
    (policy + value) is trained by AdamW on a mirrored replay buffer. Training checkpoints
    atomically every iteration and resumes after a crash. 79 pytest tests check the engine
    against a naive grid and the solver against unpruned minimax.
  ]

  #figure(
    {
      set text(7.2pt)
      let b(t, f: op-shade) = rect(fill: f, stroke: 0.5pt + op-accent, radius: 2pt, inset: 3.5pt, width: 100%, align(center, t))
      grid(columns: (1fr, 8pt, 1fr, 8pt, 1fr), row-gutter: 4pt, align: horizon,
        b[*Self-play* \ 3 procs × 64 games], [→], b[*Batched PUCT* \ 80 sims, Dir noise], [→], b[*Replay buffer* \ $(s, pi, z)$, mirror],
        [↑], [], [], [], [↓],
        b(f: rgb("#dde6f5"))[*ResNet* $f_theta$ \ policy + value], [←], b[*AdamW* \ AlphaZero loss], [←], b[*Checkpoint* \ atomic, resumable],
        [↓], [], [], [], [],
        b[*Elo ladder* \ Bradley-Terry + CIs], [↔], b(f: rgb("#dde6f5"))[*Perfect solver* \ negamax α-β, TT], [↔], b[*1,000 solved* \ held-out positions],
      )
    },
    caption: [Training loop (top two rows) and evaluation (bottom). The solver labels every test
    position exactly and plays the agent.],
  )

  #figure(image("../results/elo_main.png", width: 88%),
    caption: [Elo of every fifth checkpoint (MCTS 50, 95% bootstrap CI, 98 games per pair) against
    random play (0) and pure MCTS with 500 rollouts.])

  #colbreak()

  #op-section("Measured")[
    #measured(columns: (1fr, auto), align: (left, right),
      header: ("Result (final net, iteration 40)", "Value"),
      [Value-preserving moves, MCTS 100 (n = #acc.n_positions)], [#pct(last.mcts100.value_preserving)],
      [Exactly optimal moves, MCTS 100], [#pct(last.mcts100.optimal)],
      [Same search, untrained net (baseline)], [#pct(first.mcts100.value_preserving)],
      [Raw policy, no search], [#pct(last.policy.value_preserving)],
      [Test-time search: 0 → 800 sims], [#pct(srow(0).value_preserving) → #pct(srow(800).value_preserving)],
      [Elo vs random: iteration 0 → 40], [#rnd(elo.elo.iter0) → #rnd(elo.elo.iter40)],
      [Pure MCTS, 500 rollouts (10× more sims)], [#rnd(elo.elo.uct500)],
      [Score vs pure MCTS, head-to-head], [#pct(1 - elo.pair_score.at("uct500 vs iter40"))],
      [vs solver: won starts converted], [#won.held / #won.n],
      [Solver: empty-board column scores], [#empty.column_scores_1_to_7.map(str).join(" ")],
      [Self-play games / training wall-clock], [#tlog.map(r => r.games).sum() / #fmt1(hours) h#super[†]],
    )
    #text(7.6pt, fill: op-muted)[All positions are generated: self-play for training, uniformly random games
    for the solved test set. #super[†]Excluding two iterations stalled by laptop sleep. "Value-preserving" means the move keeps the exact win/draw/loss outcome.]
  ]

  #figure(image("../results/ablations.png", width: 100%),
    caption: [Ablations at an equal 15-iteration budget (95% CIs). A seed replicate of the main config differs
    by as much as any ablation: shrinking the net 6× weakens only its raw policy, and removing Dirichlet
    noise has no measurable effect. Training longer (iteration 40) helps most.])

  #op-section("Findings")[
    Search turns a mediocre policy into a strong player, but against perfect play the agent
    still loses. Its first decisive error comes on average at ply
    #fmt1(fa.vs_solver_openings.mean_first_error_ply), about
    #rnd(fa.vs_solver_openings.mean_plies_from_error_to_end) plies before the end, which is beyond
    what 200 simulations can see. The value head, trained on self-play outcomes rather than exact
    values, gets the solver's sign right in only #pct(fa.by_value.win.value_sign_ok) of won and
    #pct(fa.by_value.draw.value_sign_ok) of drawn positions.
  ]

  #figure(image("../results/accuracy_vs_sims_main.png", width: 68%),
    caption: [Test-time search on the final net: more simulations help monotonically, with diminishing returns.])
]

#core-math(
  widths: (1.25fr, 1.15fr, 0.85fr, 0.75fr),
  ($ a^* = op("argmax")_a [Q(s,a) + c P(s,a) sqrt(1 + N(s)) / (1 + N(s,a))] $,
   [PUCT selection in the tree (`mcts.py`)]),
  ($ ell = (z - v)^2 - sum_a pi(a) log p(a) + lambda norm(theta)^2 $,
   [AlphaZero loss: value MSE + policy cross-entropy (`train.py`)]),
  ($ pi(a) = N(s_0,a)^(1\/tau) / (sum_b N(s_0,b)^(1\/tau)) $,
   [visit-count policy target, $tau = 1 -> 0$ after ply 10 (`selfplay.py`)]),
  ($ v(s) = max_a -v(s dot a) $,
   [negamax; with α-β window and TT (`solver.py`)]),
)
#v(-2pt)
#demonstrates[implementing a research RL algorithm end to end under a tight compute budget,
building an exact baseline (a perfect solver) to measure it against, and reporting where it
falls short, with confidence intervals and controlled ablations.]

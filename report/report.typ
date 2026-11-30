// Technical report for alphazero-c4. Compile from the repo root:
//   ..\_tools\.venv\Scripts\python -c "import typst; typst.compile('report/report.typ', output='report/alphazero-c4-report.pdf', root='..')"
// Every number is read from results/*.json at compile time (see the #let bindings below),
// so the text cannot drift from the measured outputs.
#import "../../_templates/report.typ": *

// ------------------------------------------------------------------ data
#let acc = json("../results/accuracy_main.json")
#let sims = json("../results/accuracy_vs_sims_main.json")
#let elo = json("../results/elo_main.json")
#let vs = json("../results/vs_solver_main.json")
#let abl = json("../results/ablations.json")
#let fa = json("../results/failure_analysis.json")
#let bench = json("../results/solver_bench.json")
#let empty = json("../results/solver_empty_board.json")
#let tlog = read("../results/train_log_main.jsonl").split("\n").filter(l => l.trim() != "").map(l => json(bytes(l)))

#let fmt1(x) = { let s = str(calc.round(x, digits: 1)); if not s.contains(".") { s += ".0" }; s }
#let pct(x) = fmt1(100 * x) + "%"
#let rnd(x) = str(int(calc.round(x)))
#let ci(lohi) = "[" + rnd(lohi.at(0)) + ", " + rnd(lohi.at(1)) + "]"
#let pci(lohi) = "[" + fmt1(100 * lohi.at(0)) + ", " + fmt1(100 * lohi.at(1)) + "]"
#let last = acc.rows.last()
#let first = acc.rows.first()
#let srow(s) = sims.rows.filter(r => r.sims == s).first()
#let total-games = tlog.map(r => r.games).sum()
#let total-pos = tlog.last().total_positions
#let hours = tlog.map(r => r.t_total).sum() / 3600
#let slow = tlog.filter(r => r.t_total > 2000)
#let med-t = { let t = tlog.map(r => r.t_total).sorted(); let n = t.len(); (t.at(calc.div-euclid(n - 1, 2)) + t.at(calc.div-euclid(n, 2))) / 2 }
#let stall-h = slow.map(r => r.t_total).sum() / 3600
#let ab(run, key, m) = abl.accuracy.at(run).at(key).at(m)

#show: report.with(
  title: "alphazero-c4",
  subtitle: "Self-play reinforcement learning for Connect Four on a laptop CPU, measured against a perfect solver",
  author: "Sarthak Narang",
  date: "December 2026",
  repo: "https://github.com/SarthakNarang123/alphazero-c4",
  keywords: ("AlphaZero", "Monte Carlo tree search", "PUCT", "alpha-beta", "Connect Four", "self-play", "Elo"),
  abstract: [
    I implement an AlphaZero-style agent for Connect Four from scratch and train it on an
    8-thread laptop CPU with no GPU: #total-games self-play games over #tlog.len() iterations
    (#total-pos positions). Because Connect Four is solved, I also built a *perfect solver*
    (negamax with alpha-beta pruning, a transposition table, null-window search and threat-based
    move ordering, after Pons). I verified it against unpruned minimax and the known
    empty-board result, and use it as ground truth. On #acc.n_positions held-out solved positions,
    the final network with 100 MCTS simulations plays a move that preserves the game-theoretic
    value in #pct(last.mcts100.value_preserving) of positions and an exactly optimal move in
    #pct(last.mcts100.optimal). The same search with an *untrained* network already reaches
    #pct(first.mcts100.value_preserving), so I report learning gains relative to that baseline.
    On an Elo ladder (Bradley-Terry fit, bootstrap CIs) the agent rises from
    #rnd(elo.elo.iter0) to #rnd(elo.elo.iter40) Elo above random play and passes a pure
    Monte Carlo tree search baseline that uses 10× more simulations. Against perfect play it
    still loses: it converts only #vs.openings.by_theoretical.at("1").held of
    #vs.openings.by_theoretical.at("1").n theoretically won starting positions. Controlled
    15-iteration ablations measure the effect of network size and of Dirichlet root noise
    against a seed replicate of the main configuration. A failure analysis locates the
    remaining errors. Everything in this report is read from files produced by scripts in the
    repository.
  ],
)

= Introduction

AlphaZero @silver2018 showed that a single algorithm can reach superhuman strength in
chess, shogi and Go from self-play alone. A neural network proposes moves and evaluates
positions, Monte Carlo tree search (MCTS) turns those guesses into stronger move
choices, and the search results become the network's next training targets. The
original systems used thousands of TPUs. This project asks a smaller question: *what does
the same algorithm achieve on a single laptop CPU in a few hours, and how far is it from
perfect play?*

Connect Four is a good test bed for this question for three reasons.

+ *It is small enough to train on a CPU.* There are 7 moves per position and games last at
  most 42 plies, so a network with a few hundred thousand parameters and 100 simulations per
  move gives useful play within hours.
+ *It is not trivial.* Strong play needs threat analysis many moves deep. In particular,
  the parity of threats (which player will be forced to fill which row) decides most games
  between good players @allis1988.
+ *It is solved.* The first player wins with perfect play, starting in the centre column
  @allen1989 @allis1988. A perfect solver therefore gives *exact ground truth* for any
  position, which most self-play projects lack. Instead of only comparing the agent with
  itself or with weak baselines, I can count exactly how often it plays a correct move.

The contributions of this repository are:

- a 64-bit bitboard engine (@sec-engine) tested against a naive reference;
- a perfect solver (@sec-solver) following Pons' design @pons, compiled with numba
  @numba. I verified it against an unpruned minimax and against the known empty-board values,
  and found and fixed a subtle integer-division porting bug;
- a batched PUCT MCTS, residual policy/value network and multiprocess self-play training
  loop with checkpoint/resume (@sec-mcts, @sec-net, @sec-train);
- an evaluation protocol with three complementary views: solver move accuracy on held-out
  positions, a Bradley-Terry Elo ladder with bootstrap confidence intervals, and games
  against the solver (@sec-eval);
- results, ablations and a failure analysis that state where the agent falls short
  (@sec-results to @sec-failure).

#note[
  *Data provenance.* No external data is used. All positions are generated by the code:
  self-play games for training, uniformly random games for the test set. Every number in
  this report is read at compile time from a JSON file in `results/`, and each JSON file is
  written by a script in `experiments/` (@app-repro).
]

= Background

== Connect Four

Two players alternately drop stones into one of seven columns of a vertical 7×6 grid. A
stone falls to the lowest empty cell. The first player to align four stones horizontally,
vertically or diagonally wins. If all 42 cells fill with no four in a row, the game is a draw.
Allen @allen1989 and Allis @allis1988 independently showed in 1988 that the first player wins
with perfect play. Allis' program VICTOR combined rule-based threat analysis with search;
Allen used brute-force search.

== Minimax, negamax and alpha-beta

For a two-player zero-sum game with perfect information, the minimax value of a position is
defined recursively from the terminal outcomes. Writing every value from the point of view of
the player to move gives the *negamax* form
$ v(s) = max_(a in A(s)) -v(s dot a), $ <eq-negamax>
with $v$ of a terminal position given by the rules. Alpha-beta pruning @knuth1975 searches the
same tree with a window $(alpha, beta)$ and skips subtrees that cannot change the result. With
good move ordering it visits roughly the square root of the number of nodes plain minimax
visits @knuth1975. Searching with a *null window* $(beta - 1, beta)$ only answers the
question "is $v >= beta$?", but prunes much more. A sequence of null-window searches can
find the exact value, as in MTD(f) @plaat1996.

== Monte Carlo tree search

MCTS builds a search tree incrementally. Each simulation descends from the root by a
selection rule, expands a leaf, evaluates it, and backs the result up the path. UCT
@kocsis2006 selects with the UCB1 bandit rule, and Coulom @coulom2006 introduced the
modern formulation for Go. Browne et al. @browne2012 survey the family. AlphaGo Zero and
AlphaZero @silver2017 @silver2018 replace random rollouts with a learned value $v(s)$ and
bias selection with a learned prior $P(s, a)$. That selection rule is PUCT, a variant of
Rosin's predictor-UCB @rosin2011, and @sec-puct derives it.

== Self-play reinforcement learning

AlphaZero's training loop is a form of approximate policy iteration. Search with the current
network is a *policy improvement operator*: the visit distribution $pi$ at the root is a
stronger policy than the raw prior $p$. The game outcome $z$ gives an unbiased estimate of the
value under self-play. Training the network towards $(pi, z)$ improves the prior and value,
which improves the next round of search. Anthony et al. @anthony2017 describe the same idea
as *expert iteration*.

= Bitboard engine <sec-engine>

== Layout

The board is stored in a 64-bit integer with *seven bits per column*: six for the playable
cells and one always-empty sentinel bit on top (@fig-layout). Cell $(c, r)$ (column $c$ from
the left, row $r$ from the bottom) is bit $7c + r$. A position is a pair of bitboards:

- `mask`: every occupied cell (both players);
- `position`: the cells of the *player to move*.

The opponent's stones are `position XOR mask`. Because the encoding is relative to the player
to move, every function is colour-blind. After a move we flip `position ^= mask`, and the
new player to move again finds their own stones in `position`. This is the representation
used by Pons @pons.

#figure(
  {
    set text(8pt)
    let cell(i) = rect(width: 22pt, height: 15pt, inset: 2pt, stroke: 0.4pt + muted,
      fill: if calc.rem(i, 7) == 6 { luma(225) } else { white }, align(center + horizon, str(i)))
    grid(columns: 7, gutter: 1pt,
      ..range(6, -1, step: -1).map(r => range(7).map(c => cell(7 * c + r))).flatten())
  },
  caption: [Bit index of each cell. Column $c$ occupies bits $7c$ to $7c + 6$; the grey top
  row is the always-zero sentinel. Shifting by 1 moves vertically, by 7 horizontally, and by 6
  or 8 diagonally. The sentinel stops a horizontal or diagonal shift from wrapping one
  column's top into the next column's bottom.],
) <fig-layout>

== Moves

Let $B$ be the bitboard with only the bottom bit of every column set. Playing column $c$
uses one addition:
$ "mask"' = "mask" or ("mask" + B_c), $
where $B_c = 2^(7c)$. Adding one at the bottom of column $c$ carries through the occupied cells
of that column and sets the first empty bit. The column is full when its top playable bit
$2^(7c + 5)$ is set in `mask`. Because of the sentinel, the carry never reaches the next column.

== Four-in-a-row detection

For a stone set $x$ and a direction $d in {1, 7, 6, 8}$ (vertical, horizontal and the two
diagonals), $m = x and (x >> d)$ marks stones that have a neighbour $d$ bits further on, and
$m and (m >> 2d)$ is non-zero exactly when four stones are aligned. That is 4 shifts and 4 ANDs
per direction, with no loops over cells.

The solver also needs the set of *empty cells that would complete a four* (Pons'
`compute_winning_position`). For each direction, an empty cell wins if it has three own
stones directly before it, two before and one after, one before and two after, or three after.
Each of these patterns is an AND of shifted copies of $x$. For example, "three before" is
$(x << d) and (x << 2d) and (x << 3d)$. Vertically, only "three below" is possible. The result
is masked with the empty cells. A stone in a playable cell of this set is an *immediate threat*.

== Position key

Two different positions can have the same `position` bitboard, but the sum
`position + mask` is unique. In each column it adds a 1 just above the column's topmost stone
(one stone above the occupied run), so the key encodes the column heights and the
side-to-move's stones. The key fits in 49 bits.

== Tests

`tests/test_board.py` compares the engine with a naive implementation on a 2-D array over 20
random games: stone counts, four-in-a-row detection for both players, the full set of winning
cells for both players, and the equivalence `is_winning_move(c) ⟺ play(c).last_player_won()`.
It also checks that mirroring is an involution that preserves wins, and that keys are unique
over 200 random games.

= Perfect solver <sec-solver>

== Score

Following Pons @pons, the solver computes a *strong* score that measures how fast a game is
won, not just who wins. If the player to move can force a win with their $k$-th stone, the
score is $22 - k$. A forced loss gets the negative of the winner's score, and a draw scores 0.
An immediate win at ply $n$ (with $n$ stones on the board) therefore scores
$floor((43 - n)/2)$, and scores lie in $[-18, 18]$. The sign gives the game-theoretic value, and
the magnitude separates a quick win from a slow one, which matters when deciding whether a
move is *exactly* optimal.

== Search

`_negamax(position, mask, moves, alpha, beta)` assumes the player to move *cannot* win
immediately (the caller checks that first) and returns a value with the usual alpha-beta
contract: $<= alpha$ if the true value is $<= alpha$, $>= beta$ if it is $>= beta$, exact otherwise.
Its steps are:

+ *Non-losing moves.* Compute the opponent's winning cells $W$. If the opponent has two or
  more immediate threats, every move loses: return $-floor((42 - n)/2)$. If they have exactly
  one, that cell is the only candidate. Also remove every move directly *below* a cell in $W$,
  since playing it would let the opponent win on top.
+ *Draw.* If $n >= 40$ and we survive, the game is drawn.
+ *Static bounds.* We cannot win on this move and the opponent cannot win on the next, so
  $-floor((40 - n)/2) <= v <= floor((41 - n)/2)$. These bounds tighten $alpha$ and $beta$ and can cut off
  immediately.
+ *Transposition-table bound.* If the table holds an upper bound for this key, it lowers $beta$.
+ *Move ordering.* Candidate moves are sorted by the number of winning cells they create
  (threats), with ties broken centre-first in the order 4, 3, 5, 2, 6, 1, 7 (1-based). Good
  ordering is what makes alpha-beta efficient.
+ *Recurse* with the negated window, and cut off as soon as $v >= beta$.
+ *Store* the final $alpha$ in the table as an upper bound.

== Transposition table

The table has a prime number of entries, $M$ = 8,388,617. Each entry holds 32 key bits and a
one-byte value. The index is $k mod M$ and the stored tag is $k mod 2^32$. Because $M$ is odd and
$M dot 2^32 > 2^49$, the Chinese remainder theorem says the pair $(k mod M, k mod 2^32)$ determines
any 49-bit key uniquely, so the table has *no false hits*. Collisions only overwrite entries.
Only upper bounds are stored: the value after a search that did not cut off is at least the true
value, because every child returned a value $<= alpha$. Any stored entry is therefore valid in
any later search, and the table can be shared across calls.

== Iterative null-window search

`_solve` first returns the immediate-win score if one exists. Otherwise it keeps an interval
$[ell, u]$ that contains the score, initialised from the static bounds, and repeatedly runs a
null-window search at a probe $m$:
$ r = "negamax"(m, m + 1); quad r <= m => u <- r, quad r > m => ell <- r. $
The probe is biased towards 0 ($m <- floor(ell \/ 2)$ or $floor(u \/ 2)$), because narrow windows
near 0 are cheapest to refute. The loop stops when $ell = u$. A *weak* solve uses only the
interval $[-1, 1]$ and returns just the sign.

== Verification

Two checks establish correctness.

+ *Against unpruned minimax.* `tests/test_solver.py` compares the solver with a plain
  recursive minimax that uses the same score definition, on 40 random 31-ply positions. The
  scores must match exactly, and the weak solve must match the sign.
+ *Against the known result.* The empty-board analysis (the score of each of the seven first
  moves) is #empty.column_scores_1_to_7.map(str).join(", ") for columns 1 to 7. Only the
  centre wins, columns 3 and 5 draw, and the outer columns lose. This matches the published
  solution @allis1988 @allen1989 @pons.

#note[
  *A porting bug found by the tests.* Pons' C++ writes bounds like `-(W*H - moves)/2`. C++
  integer division *truncates* toward zero, but Python's and numba's `//` *floors*. So
  `-(11)//2` is $-6$ in Python where C++ gives $-5$. The resulting bound was one point too
  loose, and 4 of the 40 brute-force comparisons failed by exactly one point. The fix is
  `-((W*H - moves)//2)`. The search was otherwise "working": it returned plausible scores and
  the correct sign. Only an independent reference implementation exposed the bug.
]

== Cost

@tab-bench reports solver cost by game phase, measured on a sample of the test positions
(`experiments/bench_solver.py`). Late positions are solved in milliseconds. The empty board
takes #fmt1(bench.empty_board_seconds / 3600) hours with this implementation, measured
while other jobs were sharing the CPU. That cost is why games against the solver start
mostly from 8-ply openings (@sec-eval). Pons' C++ solver with an opening book is much faster.
Writing one is future work.

#figure(
  result-table(columns: 5, align: (left, right, right, right, right),
    header: ([Plies played], [Positions], [Median time (ms)], [Max time (ms)], [Nodes / s]),
    ..bench.by_phase.pairs().map(((k, v)) => (k, str(v.n), fmt1(1000 * v.median_s),
      fmt1(1000 * v.max_s), str(int(v.nodes_per_s)))).flatten()),
  caption: [Strong-solve cost for one `analyze` call (all seven moves) by game phase, measured
  with a cold transposition table for each position, under shared CPU load.],
) <tab-bench>

= Monte Carlo tree search <sec-mcts>

== Tree statistics

Each node $s$ stores, for each column $a$, a prior $P(s, a)$, a visit count $N(s, a)$ and a
total value $W(s, a)$, from the point of view of the player to move at $s$. The mean value is
$Q(s, a) = W(s, a) \/ N(s, a)$, and an unvisited edge has $Q = 0$ (first-play urgency 0).
Terminal positions are detected when the child is created. If the move wins, the child's
player to move has lost and has value $-1$. If it fills the board, the value is 0.

== PUCT selection <sec-puct>

Selection descends from the root by
$ a^* = op("argmax")_a [ Q(s, a) + c_"puct" P(s, a) sqrt(1 + N(s)) / (1 + N(s, a)) ], quad N(s) = sum_b N(s, b). $ <eq-puct>

*Where it comes from.* UCB1 for a bandit with $K$ arms picks
$op("argmax")_a [hat(mu)_a + c sqrt(ln t \/ n_a)]$. The exploration bonus shrinks as an arm is
sampled more. With a prior, it is natural to spread exploration *in proportion to the
prior*. Rosin's predictor-UCB @rosin2011 adds a term proportional to the predicted arm quality,
and AlphaGo Zero @silver2017 simplifies it to @eq-puct. Three properties make the form sensible.

+ *Visits follow the prior when there is no information.* With all $Q = 0$, maximising
  $P_a \/ (1 + N_a)$ greedily makes $N_a$ grow roughly in proportion to $P_a$. At equilibrium
  every arm has about the same value of $P_a\/(1 + N_a)$.
+ *Exploration decays like* $sqrt(N(s)) \/ N(s, a)$. The bonus of a frequently chosen edge
  falls as $1\/N(s, a)$, while the $sqrt(N(s))$ factor keeps rarely visited edges eligible as
  the parent's total grows. Each edge keeps being revisited, but at a vanishing rate.
+ *Value takes over.* $Q$ is bounded in $[-1, 1]$ and the bonus vanishes, so for large $N$
  the most-visited move is the one with the highest backed-up value.

I use $sqrt(1 + N(s))$ instead of $sqrt(N(s))$ so that the very first selection at a newly
expanded node follows the prior. With $sqrt(0) = 0$ every bonus would be zero, and argmax
would always pick column 1. All experiments use $c_"puct" = 2$.

== Expansion, evaluation and backup

A non-terminal leaf $s_L$ is evaluated by the network, giving $(p, v) = f_theta(s_L)$. Its
priors are set to $p$ restricted to legal moves and renormalised. The value $v$ is backed up
along the path. Because values are from the mover's point of view, the sign flips at every
ply: for the edge $(s_i, a_i)$ at depth $i$, $W(s_i, a_i) += (-1)^(L - i) v$. Terminal leaves skip
the network and back up their exact value.

== Root noise and temperature

During self-play the root priors are mixed with Dirichlet noise,
$P(s_0, a) <- (1 - epsilon) P(s_0, a) + epsilon eta_a$, with $eta tilde "Dir"(alpha)$ and
$epsilon = 0.25$. AlphaZero scales $alpha$ inversely with the typical number of legal moves
(0.3 for chess, 0.03 for Go) @silver2018. With about 7 legal moves I use $alpha = 1.0$, which
gives fairly flat noise vectors. The move is sampled from the visit distribution
$pi(a) prop N(s_0, a)^(1\/tau)$ with temperature $tau = 1$ for the first 10 plies, and is the
most-visited move ($tau -> 0$) afterwards. This makes self-play openings diverse without
spoiling late-game play. Evaluation games use no noise and $tau -> 0$.

== Batching across games

On a CPU, a forward pass for one position costs about as much as one for dozens, so
evaluating leaves one at a time would waste most of the compute. The search therefore runs
*many independent trees in lock-step*. Each round descends every tree once, collects all
non-terminal leaves, evaluates them in one batched forward pass, and then expands and backs up
each tree. Since each tree contributes at most one leaf per round, there are no conflicts
within a tree and no need for virtual loss. Self-play runs 64 games per worker, so batches
start at 64 positions and shrink as games finish.

== Pure-MCTS baseline

The same code with a different evaluator gives the classic *UCT with random rollouts* baseline
@kocsis2006 @browne2012: uniform priors, and the value of a leaf is the result of one uniformly
random playout. It uses no learned knowledge and serves as an anchor in the Elo ladder (with 500
simulations per move).

= Policy/value network and loss <sec-net>

== Input encoding

The network sees two $6 times 7$ binary planes: the stones of the player to move and those of the
opponent. Because the encoding is relative to the mover, the network needs no side-to-move
plane. It still has to infer from stone counts whose parity situation it is in, and that turns
out to matter (@sec-failure). The encoding is computed in vectorised NumPy from the bitboards.

== Architecture

#figure(
  result-table(columns: 3, align: (left, left, right),
    header: ([Block], [Layers], [Output]),
    [Stem], [3×3 conv, 64 ch, BatchNorm, ReLU], [$64 times 6 times 7$],
    [Body], [5 residual blocks: (3×3 conv, BN, ReLU, 3×3 conv, BN) + skip, ReLU], [$64 times 6 times 7$],
    [Policy head], [1×1 conv to 2 ch, BN, ReLU, linear $84 -> 7$], [7 logits],
    [Value head], [1×1 conv to 1 ch, BN, ReLU, linear $42 -> 64$, ReLU, linear $64 -> 1$, tanh], [$v in [-1, 1]$],
  ),
  caption: [Main network (#abl.params.main parameters): a scaled-down AlphaZero network
  with residual blocks @he2016 and batch normalisation @ioffe2015. The ablation net uses 32
  channels and 3 blocks (#abl.params.small parameters).],
) <tab-arch>

Illegal moves are masked to $-infinity$ before the softmax at inference, so the prior is a
distribution over legal columns only.

== Loss

For a training example $(s, pi, z)$ with network output $(p, v) = f_theta(s)$, the AlphaZero loss
@silver2017 @silver2018 is
$ ell(theta) = (z - v)^2 - sum_a pi(a) log p(a) + lambda norm(theta)^2. $ <eq-loss>

*Interpretation.* The value term is the negative log-likelihood of $z$ under a Gaussian with
mean $v$ (up to constants), so $v$ estimates $EE[z | s]$, the expected self-play outcome. The
policy term is the cross-entropy $H(pi, p) = H(pi) + "KL"(pi || p)$. Since $H(pi)$ does not depend
on $theta$, minimising it pulls the prior towards the search's visit distribution: the search
distils its improvement into the network. Both terms are of order 1, so no weighting is used.
The $L_2$ term is applied as decoupled weight decay (AdamW @loshchilov2019) with
$lambda = 10^(-4)$.

== Augmentation

Connect Four is symmetric under left-right reflection. Each sampled example is mirrored with
probability 1/2 (both planes reversed by column and $pi$ reversed), which doubles the effective
data at no cost. The test `test_replay_buffer_roundtrip_and_mirror` checks that the mirrored
stone and the mirrored policy target end up in the same column.

= Self-play training loop <sec-train>

#figure(
  {
    set text(8pt)
    let b(t, f: shade) = rect(fill: f, stroke: 0.5pt + accent, radius: 2pt, inset: 4pt, width: 100%, align(center, t))
    grid(columns: (1fr, 10pt, 1fr, 10pt, 1fr, 10pt, 1fr), align: horizon, row-gutter: 5pt,
      b[*3 worker processes* \ load `latest.pt` \ 64 games each], [→],
      b[*Batched PUCT* \ 80 sims, noise, $tau$ schedule], [→],
      b[*Replay buffer* \ last 100k positions \ $(s, pi, z)$], [→],
      b[*AdamW updates* \ batch 256, mirror aug.],
      [], [], [], [], [], [], [↓],
      b(f: white)[*Elo ladder* \ checkpoints vs anchors], [←], b(f: white)[*Frozen checkpoint* \ every 5 iterations], [←],
      b(f: white)[*Atomic save* \ net, optimizer, buffer, log], [←], b[*iteration done*],
    )
  },
  kind: image,
  caption: [One training iteration. Self-play workers always use the latest network (no gating, as in
  AlphaZero). The checkpoint and buffer are written atomically after every iteration, so an
  interrupted run resumes by re-running the same command.],
) <fig-loop>

Each iteration (@fig-loop):

+ *Self-play.* Three worker processes (`multiprocessing`, spawn context, one PyTorch thread
  each) load the latest network and each play 64 games concurrently with 80 simulations per
  move.
+ *Buffer.* The new positions, typically 4,000 to 6,000 per iteration, are appended to a FIFO
  replay buffer holding the most recent 100,000 positions, about 20 iterations of play.
+ *Training.* The network takes $"steps" = floor(n_"new" dot 6 \/ 256)$ AdamW steps (learning rate
  $10^(-3)$) on minibatches of 256 sampled uniformly from the buffer. Each new position is
  sampled about 6 times on average while it is recent.
+ *Checkpointing.* Network, optimizer state, buffer and a log line are written via temporary
  files and atomic renames. A frozen copy is kept every 5 iterations for evaluation.

There is no gating (AlphaGo Zero's "new network must beat the old one" test), following
AlphaZero @silver2018. The main run used #tlog.len() iterations, #total-games games and
#total-pos positions. The iterations' wall-clock times sum to #fmt1(hours) h. Two of them
(iterations #slow.map(r => str(r.iteration)).join(" and ")) took #fmt1(stall-h) h together instead of the
usual ~#rnd(med-t / 60) minutes each, almost certainly because the
laptop slept, so the actual compute was about #fmt1(hours - stall-h) h. @app-hyper lists all hyperparameters.

= Testing and engineering decisions <sec-tests>

== Test suite

Search and learning code fails quietly. A wrong sign in the backup, an off-by-one in a bound or
a mirrored policy target that points to the wrong column all still produce a program that runs
and plays *something*. The test suite therefore checks each component against an independent
reference wherever one exists (@tab-tests).

#figure(
  result-table(columns: 3, align: (left, right, left),
    header: ([File], [Tests], [What is checked, and against what]),
    [`test_board.py`], [27], [Moves, wins, threat cells for both players and key uniqueness, against a naive 2-D grid scan
      over 20 random games; mirror symmetry; illegal and post-win moves rejected],
    [`test_solver.py`], [41], [Exact strong score against unpruned minimax on 40 random 31-ply positions; weak-solve
      sign; `analyze` consistent with `solve`],
    [`test_mcts_selfplay.py`], [8], [MCTS with a value-free evaluator takes an immediate win and blocks an
      immediate threat; batched visit counts; input planes; self-play targets ($pi$ sums to 1,
      $z$ alternates sign along a game, the last mover wins); replay buffer save/load and
      mirroring; the solver player converts every theoretically won position against random play;
      pure MCTS beats random],
    [`test_evaluate.py`], [3], [Elo fit recovers known ratings (0, 200, 500) from 9,000 synthetic games to within
      30 to 40 Elo; all-draw games give equal ratings; accuracy metric on a hand-made example],
  ),
  caption: [The 79 tests (`python -m pytest -q`, about 30 s).],
) <tab-tests>

Two of these tests paid for themselves during development. The brute-force solver comparison
found the floor-division bug (@sec-solver). The weak-solve sign test exposed that
`solve(weak=True)` returns the exact score, not $plus.minus 1$, when the mover can win
immediately. That is harmless, but the API and its documentation had to say so.

== Engineering decisions

- *Numba instead of C for the solver.* A C extension would be faster, but numba keeps the
  whole project in one language that the reader can step through, and it reaches about
  #str(int(calc.round(bench.by_phase.at("14-17").nodes_per_s / 1e6, digits: 1))) million
  nodes per second (@tab-bench), which is fast enough for the positions the evaluation needs.
  The cost is a type discipline: every constant is cast to `uint64` because mixing it with a
  Python `int` silently promotes to `float64`.
- *Lock-step batching instead of virtual loss.* Running many independent games and taking one
  leaf per tree per round gives large batches without virtual loss, which would otherwise be
  needed to stop several simulations in one tree from picking the same leaf. Self-play
  naturally has many independent games, so nothing is lost.
- *No tree reuse.* Reusing the subtree of the chosen move would save roughly the visits already
  spent on it, but it complicates root noise (which would have to be re-applied to an already
  expanded node) and the bookkeeping of the visit targets. I chose simplicity. This is an easy
  speed-up for the future.
- *Processes, not threads, for self-play.* Python's global interpreter lock serialises the
  tree code, so each worker is a separate process with one PyTorch thread. The pool uses the
  `spawn` start method (the only one on Windows), and workers load the latest network from disk
  each iteration instead of receiving it by pickling.
- *Atomic checkpoints.* The network and buffer are written to temporary files and renamed into
  place, so a crash or sleep at any moment leaves the previous complete checkpoint. This
  mattered in practice: the main run survived a laptop sleep without losing an iteration.
- *Everything from files.* Each figure and number is produced by a script into `results/`, and
  this report reads those files at compile time, so a re-run changes the report consistently.

= Evaluation methodology <sec-eval>

== Held-out solved test set

`experiments/make_positions.py` plays *uniformly random* games to a random target ply between
10 and 32 and keeps a position only if (i) the game is not over, (ii) the side to move has
no immediate win (those are trivial), and (iii) not all legal moves have the same exact score
(otherwise every move would count as correct). Each kept position is analysed by the solver
(the exact score of every column). #acc.n_positions positions were kept. They never appear in
training, which only sees self-play positions.

Two accuracy metrics are used:

- *value-preserving:* the chosen move has the same game-theoretic sign (win, draw or loss) as
  the best move. This is the "does it blunder?" metric.
- *exactly optimal:* the chosen move has the maximum exact score (fastest win, slowest loss).
  This is stricter, because it also requires the fastest of several winning lines.

*Caveat.* Random-play positions are not the positions a strong player meets. They are often
lopsided and decided by short tactics, which a few dozen simulations of search find even
with an untrained network. For that reason I always report the iteration-0 network (random
weights) with the same search as a baseline.

== Elo ladder

Players are random play, pure MCTS with 500 rollouts (UCT-500), and every fifth checkpoint
searching with 50 simulations. Deterministic players would replay the same game repeatedly,
so each pairing plays all 49 two-ply openings with both colours (98 games). Pairs within two
ladder steps play each other, and the final checkpoint also plays both anchors directly
(#elo.pair_score.len() pairs in total). Ratings follow the Bradley-Terry model @bradley1952
in Elo units @elo1978,
$ P(i "beats" j) = 1 / (1 + 10^((R_j - R_i)\/400)), $ <eq-elo>
with a draw counted as half a win for each side. Ratings are maximum-likelihood estimates
(L-BFGS) with random play fixed at 0 and a very weak Gaussian prior (s.d. 1000 Elo), which only
matters for players who win or lose every game (as in Coulom's BayesElo @coulom2007). 95%
intervals come from 200 bootstrap resamples of the games @efron1979.
`tests/test_evaluate.py` checks that the fit recovers known ratings from synthetic games.

== Games against the solver

`experiments/vs_solver.py` plays the agent (200 simulations, no noise) against the solver, which
picks a move with the best exact score and breaks ties at random. There are two settings: from
the empty board with the agent first and second, and from 20 random 8-ply openings with both
colours (40 games). For each game I record the game-theoretic value of the start position for
the agent and whether the agent achieved at least that result. Theoretically lost starts are
trivially "held", so the informative counts are the won and drawn starts.

= Results <sec-results>

== Training dynamics

#figure(image("../results/training_main.png", width: 100%),
  caption: [Main run. Left: policy cross-entropy and value MSE on the replay buffer. Middle: mean
  self-play game length. Right: policy loss against cumulative positions.]) <fig-train>

@fig-train shows the policy loss falling from #fmt1(tlog.first().p_loss) to
#fmt1(tlog.last().p_loss) nats and the value MSE from #str(calc.round(tlog.first().v_loss, digits: 2)) to
#str(calc.round(tlog.last().v_loss, digits: 2)). These are losses on a moving target: as the
network improves, self-play produces sharper visit distributions and more decisive results.
The mean game length rises from #fmt1(tlog.first().mean_len) to #fmt1(tlog.last().mean_len) plies.
Early networks blunder into short tactical losses. Later ones defend, so games last longer.
This is a useful sanity signal that needs no evaluation games.

== Move accuracy

#figure(image("../results/accuracy_main.png", width: 82%),
  caption: [Move accuracy on the #acc.n_positions held-out solved positions for every fifth checkpoint,
  raw policy and MCTS with 100 simulations.]) <fig-acc>

#figure(
  result-table(columns: 5, align: (left, right, right, right, right),
    header: ([Iteration], [Policy: value-pres.], [Policy: optimal], [MCTS 100: value-pres.], [MCTS 100: optimal]),
    ..acc.rows.map(r => (str(r.iteration), pct(r.policy.value_preserving), pct(r.policy.optimal),
      pct(r.mcts100.value_preserving), pct(r.mcts100.optimal))).flatten()),
  caption: [Move accuracy per checkpoint (`results/accuracy_main.json`).],
) <tab-acc>

@fig-acc and @tab-acc show the main learning result. The raw policy, playing the argmax of a
single forward pass, goes from #pct(first.policy.value_preserving) value-preserving moves
(random weights) to #pct(last.policy.value_preserving). Its exactly-optimal rate goes from
#pct(first.policy.optimal) to #pct(last.policy.optimal). With 100 simulations, value-preserving
accuracy goes from #pct(first.mcts100.value_preserving) to #pct(last.mcts100.value_preserving)
and exact optimality from #pct(first.mcts100.optimal) to #pct(last.mcts100.optimal). Most of
the gain comes in the first 25 iterations, and the curves are nearly flat after that.
The final network's raw policy (#pct(last.policy.value_preserving)) beats the untrained
network *with* 100 simulations (#pct(first.mcts100.value_preserving)): the network has
absorbed roughly what a 100-simulation search finds from scratch.

== Test-time search

#figure(image("../results/accuracy_vs_sims_main.png", width: 70%),
  caption: [Final network (iteration #sims.iteration) at different test-time simulation budgets.
  "1" on the log axis is the raw policy (0 simulations).]) <fig-sims>

Search helps at every budget (@fig-sims). Value-preserving accuracy rises from
#pct(srow(0).value_preserving) (raw policy) to #pct(srow(100).value_preserving) at 100
simulations and #pct(srow(800).value_preserving) at 800. Exact optimality improves more
steadily, from #pct(srow(0).optimal) to #pct(srow(800).optimal). Returns diminish: each doubling
of the budget past 100 simulations adds about one percentage point. The remaining errors
are therefore not mainly a matter of search effort but of a value function that is wrong in
specific positions (@sec-failure).

== Elo ladder

#figure(image("../results/elo_main.png", width: 80%),
  caption: [Elo of every fifth checkpoint (MCTS 50 simulations) with 95% bootstrap intervals; random play
  is fixed at 0, and UCT-500 is the pure-MCTS anchor.]) <fig-elo>

#figure(
  result-table(columns: 3, align: (left, right, right),
    header: ([Player], [Elo], [95% CI]),
    ..elo.elo.pairs().map(((k, v)) => (k, rnd(v), ci(elo.ci95.at(k)))).flatten()),
  caption: [Elo ladder (`results/elo_main.json`), 98 games per pair.],
) <tab-elo>

The agent's rating rises steadily (@fig-elo, @tab-elo): from #rnd(elo.elo.iter0) at iteration 0
(random weights plus 50 simulations of search) to #rnd(elo.elo.iter40) at iteration 40. It
passes UCT-500 (#rnd(elo.elo.uct500)) around iteration 25, despite searching with 10× fewer
simulations, and the final network scores #pct(1 - elo.pair_score.at("uct500 vs iter40")) against
UCT-500 head-to-head. Unlike the accuracy curve, Elo is still rising at iteration 40.
Head-to-head play is sensitive to gains in the kind of positions the agents actually reach,
which random-play test positions under-sample. The intervals are wide, about ±120 Elo,
because 98 games per pair is a small sample.

== Against the perfect solver

#figure(
  result-table(columns: 3, align: (left, right, right),
    header: ([Start positions (agent: MCTS 200)], [Games], [Agent achieved theoretical result]),
    [Theoretically won for the agent], str(vs.openings.by_theoretical.at("1").n), str(vs.openings.by_theoretical.at("1").held),
    [Theoretically drawn], str(vs.openings.by_theoretical.at("0").n), str(vs.openings.by_theoretical.at("0").held),
    [Theoretically lost (always "held")], str(vs.openings.by_theoretical.at("-1").n), str(vs.openings.by_theoretical.at("-1").held),
    [Empty board, agent first (theoretical win)], [1], [no: lost in #vs.empty_board.at(0).plies plies],
    [Empty board, agent second (theoretical loss)], [1], [lost in #vs.empty_board.at(1).plies plies (optimal defence: 41)],
  ),
  caption: [Games against the solver (`results/vs_solver_main.json`). The openings are 20 random 8-ply
  positions, each played with both colours.],
) <tab-vs>

Against perfect play the picture is sobering (@tab-vs). Of the #vs.openings.by_theoretical.at("1").n
games that started from a position the agent could win, it converted
#vs.openings.by_theoretical.at("1").held. It drew neither of the 2 drawn starts. From the empty
board, moving first, it correctly opened in column #fa.empty_board_first_move.agent_played_col_1based
(the only winning first move, score #fa.empty_board_first_move.score_of_that_move), but it later gave the
win away and lost in #vs.empty_board.at(0).plies plies.
Moving second, it lost in #vs.empty_board.at(1).plies plies, while the slowest possible loss is
41 plies, ending with the solver's 21st stone. A 90% per-move accuracy compounds: over the 10 to
15 decisions of a game, a few percent of value-losing moves per decision makes at least one
fatal mistake likely, and the solver never lets one go.

= Ablations <sec-ablations>

Each ablation run trains for 15 iterations (2,880 self-play games) and differs from the main
configuration in exactly one setting. It is compared with the main run's own iteration-15
checkpoint, i.e. after the same number of games. A second main-configuration run with a
different seed (`main_seed1`) measures how much two identical configurations differ by chance.
That is the yardstick for every other difference. Evaluation uses the same #acc.n_positions
solved positions (95% bootstrap CIs over positions, 2,000 resamples) and a round robin of 98
games per pair at 50 simulations, with Elo anchored at the main run's iteration-15 network
(@tab-abl, @fig-abl).

#let abl-name = (main: [main, seed 0], main_seed1: [main, seed 1], small: [small 32×3], nonoise: [no noise])
#figure(
  result-table(columns: 6, align: (left, right, right, right, right, right),
    header: ([Run (it. 15)], [Params], [Policy VP], [MCTS-100 VP], [MCTS-100 opt.], [Elo vs main]),
    ..("main", "main_seed1", "small", "nonoise").map(r => (
      abl-name.at(r),
      str(abl.params.at(r)),
      pct(ab(r, "policy", "value_preserving")) + " " + pci(ab(r, "policy", "value_preserving_ci95")),
      pct(ab(r, "mcts100", "value_preserving")) + " " + pci(ab(r, "mcts100", "value_preserving_ci95")),
      pct(ab(r, "mcts100", "optimal")),
      if r == "main" [0 (anchor)] else [#rnd(abl.elo.at(r)) #ci(abl.elo_ci95.at(r))],
    )).flatten(),
    [UCT-500], [--], [--], [--], [--], [#rnd(abl.elo.uct500) #ci(abl.elo_ci95.uct500)],
    [main, it. 40], str(abl.params.main_iter40),
      pct(ab("main_iter40", "policy", "value_preserving")) + " " + pci(ab("main_iter40", "policy", "value_preserving_ci95")),
      pct(ab("main_iter40", "mcts100", "value_preserving")) + " " + pci(ab("main_iter40", "mcts100", "value_preserving_ci95")),
      pct(ab("main_iter40", "mcts100", "optimal")), [--],
  ),
  caption: [Ablations at equal self-play budget (15 iterations). VP = value-preserving move rate.
  Brackets are 95% bootstrap CIs
  (`results/ablations.json`). The accuracy CIs are computed per run; the runs are evaluated on
  the same positions, so a paired test would be somewhat tighter.],
) <tab-abl>

#figure(image("../results/ablations.png", width: 100%),
  caption: [Left: value-preserving accuracy with 95% CIs. Right: round-robin Elo relative to the main
  run at iteration 15.]) <fig-abl>

#figure(image("../results/training_ablations.png", width: 100%),
  caption: [Training curves of the four 15-iteration runs. The no-noise run reaches a lower policy
  loss because its targets are sharper, not because it plays better. The small net's iterations
  take about a third of the time.]) <fig-abl-train>

== Seed variation

The two main-configuration runs end up
#fmt1(100 * calc.abs(ab("main_seed1", "mcts100", "value_preserving") - ab("main", "mcts100", "value_preserving")))
percentage points apart in MCTS accuracy and #rnd(abl.elo.main_seed1) Elo apart in play, with
identical raw-policy accuracy. *Any ablation effect smaller than this is indistinguishable
from the luck of a single run.* This is the most important number in the section: without the
replicate, small differences between runs would be easy to over-interpret.

== Network size

The small network (32 channels, 3 blocks, #abl.params.small parameters, about 6× fewer) has a
clearly weaker *raw policy*: #pct(ab("small", "policy", "value_preserving")) against
#pct(ab("main", "policy", "value_preserving")), with the CIs only just touching. With 100
simulations of search the gap disappears (#pct(ab("small", "mcts100", "value_preserving")) against
#pct(ab("main", "mcts100", "value_preserving"))), and in head-to-head play at 50 simulations the
two are level (#rnd(abl.elo.small) Elo). Search compensates for a weaker prior at this stage of
training. Meanwhile, the small network's 15 iterations took about a third of the wall-clock time
of the main run's first 15 (per-iteration times are in the training logs), because inference
dominates self-play cost. Under a fixed *time* budget, a smaller network would have played about
3× more games. Whether the larger network's capacity pays off later in training is not
answered by a 15-iteration run.

== Dirichlet noise

Turning off root noise ($epsilon = 0$) changes nothing measurable at 15 iterations: accuracy
#pct(ab("nonoise", "mcts100", "value_preserving")) against #pct(ab("main", "mcts100", "value_preserving")),
and #rnd(abl.elo.nonoise) Elo with a CI that includes 0. The likely reason is that the
*temperature schedule* already supplies exploration. The first 10 plies of every game are
sampled from the visit distribution, so self-play games diverge early without noise. The
no-noise run's policy loss is lower (`results/train_log_nonoise.jsonl`), as expected when the
targets are sharper and less noisy, but that did not translate into strength. AlphaZero's
noise matters most when a single overlooked move is decisive deep in the game. A longer run, or
a run without the temperature phase, would be needed to see it here.

#note[
  *Summary.* At an equal 15-iteration budget, neither shrinking the network about 6× nor
  removing Dirichlet noise produced a difference larger than the seed-to-seed variation,
  except that the small net's raw policy is weaker. The step from iteration 15 to
  iteration 40 of the main run
  (+#fmt1(100 * (ab("main_iter40", "mcts100", "value_preserving") - ab("main", "mcts100", "value_preserving")))
  points with search) is larger than any ablation effect: here, training longer matters most.
]

= Failure analysis <sec-failure>

The failure analysis (`experiments/failure_analysis.py`) uses the final network on the same
test positions and the 40 opening games against the solver.

== Which positions it gets wrong

#figure(
  result-table(columns: 6, align: (left, right, right, right, right, right),
    header: ([Group], [$n$], [Policy value-pres.], [MCTS 100 value-pres.], [MCTS 100 optimal], [Value-head sign correct]),
    ..fa.by_value.pairs().map(((k, v)) => ([theoretical #k], str(v.n), pct(v.vp_policy), pct(v.vp_mcts100), pct(v.opt_mcts100), pct(v.value_sign_ok))).flatten(),
    ..fa.by_phase.pairs().map(((k, v)) => ([plies #k], str(v.n), pct(v.vp_policy), pct(v.vp_mcts100), pct(v.opt_mcts100), pct(v.value_sign_ok))).flatten(),
  ),
  caption: [Final network by theoretical value (for the side to move) and by game phase.
  "Value-head sign correct" treats $v > 1\/3$ as a predicted win, $v < -1\/3$ as a loss and values in
  between as a draw (`results/failure_analysis.json`).],
) <tab-fail>

@tab-fail separates three sources of error.

+ *Errors are failures to win, not failures to defend.* In a lost position every move is
  "value-preserving", so all value errors sit in won and drawn positions. In theoretically won
  positions the agent keeps the win #pct(fa.by_value.win.vp_mcts100) of the time with search
  (#pct(fa.by_value.win.vp_policy) without). In drawn positions it keeps the draw only
  #pct(fa.by_value.draw.vp_mcts100) of the time.
+ *The value head is the weak component.* Read as a three-way classifier, the value head
  agrees with the solver's sign on #pct(fa.by_value.win.value_sign_ok) of won,
  #pct(fa.by_value.loss.value_sign_ok) of lost and only #pct(fa.by_value.draw.value_sign_ok) of drawn
  positions. Its magnitudes barely separate the classes: the mean $|v|$ is
  #str(calc.round(fa.mean_abs_value.win, digits: 2)) on won and
  #str(calc.round(fa.mean_abs_value.draw, digits: 2)) on drawn positions. This is expected from
  the training target. $z$ is the result of *self-play* between imperfect players, so the value
  head learns "who usually wins between two copies of me", not the game-theoretic value. A
  theoretically drawn position that one side usually wins in self-play is labelled as a win.
+ *Mid-game is hardest for the raw policy.* Raw-policy accuracy is lowest at plies 18 to 23
  (#pct(fa.by_phase.at("18-23").vp_policy)). That is where Connect Four's long-horizon structure
  (threat parity, zugzwang in the upper rows) decides games and short tactics no longer do.
  Search lifts it to #pct(fa.by_phase.at("18-23").vp_mcts100), still the lowest of the four phases.

== When the games against the solver are lost

In #fa.vs_solver_openings.n_games_with_error of the 40 opening games the agent made a
value-losing move. The first such move came on average at ply
#fmt1(fa.vs_solver_openings.mean_first_error_ply), and the game then lasted
#fmt1(fa.vs_solver_openings.mean_plies_from_error_to_end) more plies on average before ending.
So the decisive mistakes are *not* one-move blunders: after the error, the solver needs about
20 plies (about 10 of its own moves) to force the win. The agent's search, at 200 simulations
spread over up to 7 moves per ply, only looks a few plies deep along its main lines.
Consequences 20 plies away are invisible to it unless the value head already knows them,
and the previous section shows it does not. This matches the classic account of Connect Four:
the game is decided by which player controls the parity of the threats in the upper rows
@allis1988, which is a global, long-range property of the position.

From the empty board as first player the agent found the only winning first move (column
#fa.empty_board_first_move.agent_played_col_1based) and later lost the win. Its opening
knowledge (play the centre) is the kind of pattern that self-play statistics teach easily.
Keeping that advantage for 30 more plies against a perfect defender is not.

== Why it still loses to perfect play

Putting this together:

- *A 90% per-move rate is far from perfect play.* Against a perfect opponent a single error
  usually decides the game, and a game contains 15 to 20 decisions for each side.
- *The errors are long-horizon:* about 20 plies pass between the mistake and the loss. Search
  at this budget cannot see that far, so correcting them requires a better value function.
- *The value function is limited by its training signal:* it learns outcomes of self-play
  between imperfect copies, not exact values, and after about 200k positions it is still
  crude (55 to 70% sign agreement on decided positions, 29% on draws).
- *Training had not converged.* Elo was still rising at iteration 40 (@fig-elo), and the
  ablations show that training longer moved the numbers more than any setting changed.
  The most direct fix is more compute.

= Limitations

- *One main training run.* The headline curves come from a single seed. The 15-iteration seed
  replicate (@sec-ablations) gives one measurement of run-to-run variation, not a distribution.
- *Test-set distribution.* Random-play positions are easier and more lopsided than positions
  from strong play. An untrained network with search already scores
  #pct(first.mcts100.value_preserving). Absolute accuracies should not be compared with numbers
  from positions sampled from expert games.
- *Small evaluation samples.* 98 games per Elo pair and 40 games against the solver give wide
  intervals. Differences of under about 150 Elo between neighbouring checkpoints are not
  individually significant.
- *Compute.* About #fmt1(hours - stall-h) h of training on three CPU processes is tiny next to
  the original AlphaZero. The flattening of the accuracy curves suggests this budget and
  network size, not the algorithm, set the ceiling here.
- *No hyperparameter search.* $c_"puct"$, the Dirichlet $alpha$, the temperature schedule,
  the learning rate and the buffer size are set from the literature and intuition, not
  tuned.
- *Shared machine.* All timings were measured while other jobs shared the CPU. They are upper
  bounds for this hardware, not careful benchmarks.

= Future work

- *Harder, more relevant test set:* positions from agent-vs-solver games or from
  stronger self-play, weighted by game phase.
- *Solver opening book* to make games from the empty board and shallow openings cheap. That
  would allow many more games against the solver.
- *Targeted training data:* mixing solver-labelled positions into training (no longer pure
  self-play, but a useful upper bound), or the auxiliary targets used by KataGo @wu2019.
- *Engineering:* tree reuse between moves, a C or numba MCTS core, and int8 inference, all
  to fit more simulations into the same budget.
- *More seeds and longer runs* to put error bars on the training curves themselves.

#bibliography("refs.bib", title: "References", style: "ieee")

#pagebreak()
#show: appendix

= Hyperparameters <app-hyper>

#figure(
  result-table(columns: 2, align: (left, left),
    header: ([Setting], [Value]),
    [Network], [64 channels, 5 residual blocks (#abl.params.main parameters)],
    [Input], [2 planes 6×7 (mover, opponent)],
    [MCTS (self-play)], [80 simulations, $c_"puct" = 2$, FPU $Q = 0$, no tree reuse],
    [Root noise], [Dirichlet $alpha = 1.0$, $epsilon = 0.25$],
    [Temperature], [$tau = 1$ for plies 0 to 9, then argmax],
    [Self-play], [3 workers × 64 concurrent games per iteration],
    [Replay buffer], [100,000 most recent positions, FIFO],
    [Optimiser], [AdamW, lr $10^(-3)$, weight decay $10^(-4)$, batch 256],
    [Steps per iteration], [$floor(6 n_"new" \/ 256)$ (each new position sampled about 6×)],
    [Augmentation], [random left-right mirror, $p = 1\/2$],
    [Iterations], [40 (main), 15 (ablations)],
    [Evaluation search], [MCTS 50 (Elo), 100 (accuracy), 200 (vs solver); no noise; $tau -> 0$],
    [Solver TT], [8,388,617 entries (prime), 32-bit tag + 8-bit value],
  ),
  caption: [All hyperparameters. Every ablation run changes exactly one row.],
)

= Reproduction <app-repro>

All commands are run from the repository root (Python 3.12, `pip install -r requirements.txt`).
Times are wall-clock on a shared 8-thread laptop CPU.

```
python -m pytest -q                              # 79 tests
python experiments/make_positions.py --n 1000     # test set, ~20 min
python experiments/train_main.py --iterations 40  # main run, ~4.5 h
bash   experiments/run_ablations.sh               # 3 ablation runs
python experiments/eval_accuracy.py --run main    # accuracy
python experiments/elo_ladder.py --run main       # Elo ladder
python experiments/vs_solver.py --sims 200        # vs solver (hours)
python experiments/export_empty_board.py          # empty-board scores
python experiments/eval_ablations.py              # ablations
python experiments/failure_analysis.py            # failure analysis
python experiments/bench_solver.py                # solver cost
python experiments/plots.py                       # all figures
```

@tab-files maps each script to the result files it writes.

The training log of the main run is copied to `results/train_log_main.jsonl`. Network
checkpoints, the replay buffer and the solver cache live in `checkpoints/`, which is not in git
(the checkpoints total about 15 MB per run and can be regenerated).

#figure(
  result-table(columns: 2, align: (left, left),
    header: ([Script], [Writes]),
    [`make_positions.py`], [`results/positions.jsonl`],
    [`train_main.py`], [`checkpoints/<run>/` (copied: `results/train_log_<run>.jsonl`)],
    [`eval_accuracy.py`], [`results/accuracy_main.json`, `results/accuracy_vs_sims_main.json`],
    [`elo_ladder.py`], [`results/elo_main.json`],
    [`vs_solver.py`], [`results/vs_solver_main.json`],
    [`export_empty_board.py`], [`results/solver_empty_board.json`],
    [`eval_ablations.py`], [`results/ablations.json`],
    [`failure_analysis.py`], [`results/failure_analysis.json`],
    [`bench_solver.py`], [`results/solver_bench.json`],
    [`plots.py`], [all `results/*.png`],
  ),
  caption: [Provenance of every result file.],
) <tab-files>

= Elo ladder: all pairings <app-pairs>

#figure(
  result-table(columns: 2, align: (left, right),
    header: ([Pairing (A vs B)], [Score of A]),
    ..elo.pair_score.pairs().map(((k, v)) => (k, str(calc.round(v, digits: 3)))).flatten()),
  caption: [Score of the first-named player in each pairing (98 games; win 1, draw ½), from
  `results/elo_main.json`. Each checkpoint scores between 0.59 and 0.77 against its
  predecessor five iterations earlier.],
)

= Games from the empty board <app-games>

The two games against the solver from the empty board, drawn from the recorded move sequences
(`results/vs_solver_main.json`). The agent (MCTS 200) has the blue stones; the number in each cell is the ply
at which that stone was played (1-based).

#let draw-game(moves, agent-first) = {
  let cols = range(7).map(_ => ())
  for (i, c) in moves.enumerate() { cols.at(c).push(i) }
  set text(7pt)
  let cell(c, r) = {
    let col = cols.at(c)
    if r < col.len() {
      let ply = col.at(r)
      let first-player = calc.rem(ply, 2) == 0
      let is-agent = first-player == agent-first
      rect(width: 20pt, height: 18pt, inset: 1pt, stroke: 0.4pt + muted, radius: 2pt,
        fill: if is-agent { accent } else { shade },
        align(center + horizon, text(fill: if is-agent { white } else { black }, str(ply + 1))))
    } else {
      rect(width: 20pt, height: 18pt, stroke: 0.4pt + luma(210), radius: 2pt)
    }
  }
  grid(columns: 7, gutter: 1.5pt, ..range(5, -1, step: -1).map(r => range(7).map(c => cell(c, r))).flatten())
}

#figure(
  grid(columns: 2, column-gutter: 30pt,
    [#draw-game(vs.empty_board.at(0).moves, true) #v(3pt) #align(center)[agent first (blue), lost in #vs.empty_board.at(0).plies plies]],
    [#draw-game(vs.empty_board.at(1).moves, false) #v(3pt) #align(center)[agent second (blue), lost in #vs.empty_board.at(1).plies plies]],
  ),
  caption: [Final positions of the two empty-board games. Blue stones are the agent's; the number is
  the ply.],
)

In both games the centre column is filled within the first seven plies. As
first player the agent's opening was correct (the only winning first move), so its decisive
error came later. Locating it exactly would require strong solves of early positions that take
hours each with this solver, which is why the failure analysis (@sec-failure) measures the
first error ply only on the 8-ply opening games.

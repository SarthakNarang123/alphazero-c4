"""PUCT Monte Carlo Tree Search, batched over many independent trees.

One search "round" descends every tree once, collects all non-terminal leaves
and evaluates them in a single network call. With e.g. 64 concurrent games this
turns 64 tiny forward passes into one batch of 64, which is what makes
CPU self-play feasible.

Conventions
-----------
* Every value is from the point of view of the **player to move** at the node
  it describes. ``W[a] / N[a]`` at node ``s`` is the mean result for the player
  to move at ``s`` after playing ``a``.
* Selection maximises  ``Q(s,a) + c_puct * P(s,a) * sqrt(1 + N(s)) / (1 + N(s,a))``
  (AlphaZero's PUCT; the ``1 +`` inside the sqrt lets the prior decide the very
  first visit instead of always taking column 0). Unvisited edges have Q = 0.
* Terminal leaves need no evaluation: the side to move has just lost (-1) or
  the board is full (0).
* No tree reuse between moves: every move starts a fresh search. This wastes
  some work but keeps root noise and statistics simple.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .board import WIDTH, Board

# evaluator(boards) -> (priors (N,7) summing to 1 over legal moves, values (N,))
Evaluator = Callable[[list[Board]], tuple[np.ndarray, np.ndarray]]


class Node:
    __slots__ = ("board", "P", "N", "W", "children", "terminal", "expanded", "legal")

    def __init__(self, board: Board, terminal: float | None = None) -> None:
        self.board = board
        self.terminal = terminal  # None, or value for the player to move
        self.expanded = False
        self.P = np.zeros(WIDTH)
        self.N = np.zeros(WIDTH)
        self.W = np.zeros(WIDTH)
        self.children: list[Node | None] = [None] * WIDTH
        self.legal = np.array([board.can_play(c) for c in range(WIDTH)])

    def expand(self, priors: np.ndarray) -> None:
        self.P = priors * self.legal
        s = self.P.sum()
        self.P = self.P / s if s > 0 else self.legal / self.legal.sum()
        self.expanded = True

    def child(self, a: int) -> "Node":
        ch = self.children[a]
        if ch is None:
            if self.board.is_winning_move(a):
                ch = Node(self.board.play(a), terminal=-1.0)  # opponent just won
            else:
                b = self.board.play(a)
                ch = Node(b, terminal=0.0 if b.is_full() else None)
            self.children[a] = ch
        return ch


class MCTS:
    """Batched PUCT search.

    Args:
        evaluator: function returning (priors, values) for a list of boards.
        n_sims: simulations (leaf evaluations or terminal visits) per root.
        c_puct: exploration constant.
        dirichlet_alpha, noise_eps: root noise ``P <- (1-eps) P + eps Dir(alpha)``,
            applied only when ``search(..., add_noise=True)`` (self-play).
        rng: numpy Generator for the noise.
    """

    def __init__(self, evaluator: Evaluator, n_sims: int = 100, c_puct: float = 2.0,
                 dirichlet_alpha: float = 1.0, noise_eps: float = 0.25,
                 rng: np.random.Generator | None = None) -> None:
        self.evaluator = evaluator
        self.n_sims = n_sims
        self.c_puct = c_puct
        self.alpha = dirichlet_alpha
        self.eps = noise_eps
        self.rng = rng or np.random.default_rng()

    # ------------------------------------------------------------ internals
    def _select(self, node: Node) -> tuple[Node, list[tuple[Node, int]]]:
        path: list[tuple[Node, int]] = []
        while node.expanded and node.terminal is None:
            q = node.W / np.maximum(node.N, 1)
            u = self.c_puct * node.P * math.sqrt(1.0 + node.N.sum()) / (1.0 + node.N)
            score = np.where(node.legal, q + u, -np.inf)
            a = int(np.argmax(score))
            path.append((node, a))
            node = node.child(a)
        return node, path

    @staticmethod
    def _backup(path: list[tuple[Node, int]], v: float) -> None:
        # v is the value for the player to move at the leaf; flip at each ply.
        for node, a in reversed(path):
            v = -v
            node.N[a] += 1
            node.W[a] += v

    def _add_noise(self, node: Node) -> None:
        legal = np.flatnonzero(node.legal)
        noise = self.rng.dirichlet([self.alpha] * len(legal))
        node.P[legal] = (1 - self.eps) * node.P[legal] + self.eps * noise

    # -------------------------------------------------------------- public
    def search(self, boards: list[Board], add_noise: bool = False) -> np.ndarray:
        """Run ``n_sims`` simulations from each board; return visit counts (N, 7).

        Boards must be non-terminal (game not over, not full).
        """
        roots = [Node(b) for b in boards]
        priors, _ = self.evaluator(boards)
        for r, p in zip(roots, priors):
            r.expand(p)
            if add_noise:
                self._add_noise(r)

        for _ in range(self.n_sims):
            pending: list[tuple[Node, list[tuple[Node, int]]]] = []
            for r in roots:
                leaf, path = self._select(r)
                if leaf.terminal is not None:
                    self._backup(path, leaf.terminal)
                else:
                    pending.append((leaf, path))
            if pending:
                pri, val = self.evaluator([leaf.board for leaf, _ in pending])
                for (leaf, path), p, v in zip(pending, pri, val):
                    leaf.expand(p)
                    self._backup(path, float(v))
        return np.stack([r.N for r in roots])


# ------------------------------------------------------------------ evaluators
def net_evaluator(net) -> Evaluator:
    """Wrap a PolicyValueNet (see net.py) as an evaluator."""
    return net.predict


def rollout_evaluator(rng: np.random.Generator | None = None) -> Evaluator:
    """'Pure MCTS': uniform priors and the result of one random playout.

    PUCT with this evaluator is a standard UCT-with-random-rollouts baseline
    that uses no learned knowledge at all.
    """
    rng = rng or np.random.default_rng()

    def evaluate(boards: list[Board]) -> tuple[np.ndarray, np.ndarray]:
        pri = np.array([[b.can_play(c) for c in range(WIDTH)] for b in boards], dtype=float)
        pri /= pri.sum(axis=1, keepdims=True)
        vals = np.empty(len(boards))
        for i, b0 in enumerate(boards):
            b, sign = b0, 1.0
            result = 0.0
            while not b.is_full():
                moves = b.legal_moves()
                c = moves[rng.integers(len(moves))]
                if b.is_winning_move(c):
                    result = sign  # player to move at b wins; sign maps to b0's side
                    break
                b = b.play(c)
                sign = -sign
            vals[i] = result
        return pri, vals

    return evaluate

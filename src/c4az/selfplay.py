"""Self-play game generation.

Many games are played concurrently so that one batched MCTS search serves all
of them. Each position yields a training example ``(board, pi, z)`` where
``pi`` is the normalised root visit distribution and ``z`` the final game
result from the point of view of the player to move in that position.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .board import WIDTH, Board
from .mcts import MCTS, Evaluator


@dataclass
class SelfPlayConfig:
    n_sims: int = 100
    c_puct: float = 2.0
    dirichlet_alpha: float = 1.0
    noise_eps: float = 0.25
    temp_moves: int = 10  # sample from visits for the first k plies, then argmax


def play_selfplay_games(evaluator: Evaluator, n_games: int, cfg: SelfPlayConfig,
                        seed: int = 0) -> tuple[list[tuple[int, int, np.ndarray, float]], list[int]]:
    """Play ``n_games`` self-play games concurrently.

    Returns:
        examples: list of ``(position, mask, pi, z)``.
        lengths: game lengths in plies (for logging).
    """
    rng = np.random.default_rng(seed)
    mcts = MCTS(evaluator, n_sims=cfg.n_sims, c_puct=cfg.c_puct,
                dirichlet_alpha=cfg.dirichlet_alpha, noise_eps=cfg.noise_eps, rng=rng)
    boards = [Board() for _ in range(n_games)]
    history: list[list[tuple[Board, np.ndarray]]] = [[] for _ in range(n_games)]
    outcome: list[float | None] = [None] * n_games  # from first player's view

    while True:
        active = [i for i in range(n_games) if outcome[i] is None]
        if not active:
            break
        visits = mcts.search([boards[i] for i in active], add_noise=cfg.noise_eps > 0)
        for i, v in zip(active, visits):
            b = boards[i]
            pi = v / v.sum()
            history[i].append((b, pi))
            if b.moves < cfg.temp_moves:
                a = int(rng.choice(WIDTH, p=pi))  # temperature 1
            else:
                a = int(rng.choice(np.flatnonzero(v == v.max())))  # temperature 0
            if b.is_winning_move(a):
                # player to move at b won; first player won iff b.moves is even
                outcome[i] = 1.0 if b.moves % 2 == 0 else -1.0
            else:
                boards[i] = b.play(a)
                if boards[i].is_full():
                    outcome[i] = 0.0

    examples = []
    for hist, z_first in zip(history, outcome):
        for b, pi in hist:
            z = z_first if b.moves % 2 == 0 else -z_first  # type: ignore[operator]
            examples.append((b.position, b.mask, pi.astype(np.float32), float(z)))
    return examples, [len(h) for h in history]

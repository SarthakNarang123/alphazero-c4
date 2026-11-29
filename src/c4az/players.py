"""Players with a batched interface, and an arena that plays many games at once.

A player maps a list of boards (all with the *same* player to move in the
arena) to a list of chosen columns. Batching lets MCTS players evaluate the
leaves of all concurrent games in one network call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .board import WIDTH, Board
from .mcts import MCTS, Evaluator
from .solver import Solver


class Player(Protocol):
    name: str

    def choose(self, boards: list[Board]) -> list[int]: ...


class RandomPlayer:
    def __init__(self, seed: int = 0) -> None:
        self.name = "random"
        self.rng = np.random.default_rng(seed)

    def choose(self, boards: list[Board]) -> list[int]:
        out = []
        for b in boards:
            m = b.legal_moves()
            out.append(m[self.rng.integers(len(m))])
        return out


class MCTSPlayer:
    """Plays the most-visited move after an MCTS search (temperature 0)."""

    def __init__(self, name: str, evaluator: Evaluator, n_sims: int, c_puct: float = 2.0,
                 seed: int = 0) -> None:
        self.name = name
        self.mcts = MCTS(evaluator, n_sims=n_sims, c_puct=c_puct, rng=np.random.default_rng(seed))
        self.rng = np.random.default_rng(seed + 1)

    def choose(self, boards: list[Board]) -> list[int]:
        visits = self.mcts.search(boards, add_noise=False)
        out = []
        for v in visits:
            best = np.flatnonzero(v == v.max())  # random tie-break
            out.append(int(self.rng.choice(best)))
        return out


class PolicyPlayer:
    """Plays argmax of the raw network policy (no search)."""

    def __init__(self, name: str, net) -> None:
        self.name = name
        self.net = net

    def choose(self, boards: list[Board]) -> list[int]:
        p, _ = self.net.predict(boards)
        return [int(np.argmax(row)) for row in p]


class SolverPlayer:
    """Perfect player: a move with the best exact score (random tie-break)."""

    def __init__(self, solver: Solver | None = None, seed: int = 0) -> None:
        self.name = "solver"
        self.solver = solver or Solver()
        self.rng = np.random.default_rng(seed)

    def choose(self, boards: list[Board]) -> list[int]:
        return [int(self.rng.choice(self.solver.best_moves(b))) for b in boards]


@dataclass
class GameRecord:
    opening: tuple[int, ...]
    first: str          # name of the player who moved first *after* the opening
    result: float       # from player a's view: +1 a won, -1 b won, 0 draw
    moves: list[int]


def play_games(a: Player, b: Player, openings: list[tuple[int, ...]]) -> list[GameRecord]:
    """For every opening, play two games (a moves next, then b moves next).

    Openings are 0-based column sequences played before the players take over;
    they give deterministic players a diverse, symmetric set of games.
    Returns records with ``result`` from the point of view of player ``a``
    (+1 a wins, -1 b wins, 0 draw) stored in ``.result``.
    """
    if len({len(o) for o in openings}) > 1:
        raise ValueError("all openings must have the same length")
    games = []
    for op in openings:
        board = Board()
        for c in op:
            board = board.play(c)
        games.append((op, board, (a, b)))
        games.append((op, board, (b, a)))

    boards = [g[1] for g in games]
    order = [g[2] for g in games]
    moves: list[list[int]] = [list(g[0]) for g in games]
    result: list[float | None] = [None] * len(games)
    ply = 0  # plies since the opening; all openings in a call share a length
    while any(r is None for r in result):
        side = ply % 2  # index into `order`: who moves now in each game
        active = [i for i, r in enumerate(result) if r is None]
        for player in (a, b):  # one batched call per player
            mine = [i for i in active if order[i][side] is player]
            if not mine:
                continue
            cols = player.choose([boards[i] for i in mine])
            for i, c in zip(mine, cols):
                bd = boards[i]
                assert bd.can_play(c), f"{player.name} played illegal move"
                moves[i].append(c)
                if bd.is_winning_move(c):
                    result[i] = 1.0 if player is a else -1.0
                else:
                    boards[i] = bd.play(c)
                    if boards[i].is_full():
                        result[i] = 0.0
        ply += 1
    return [GameRecord(g[0], g[2][0].name, float(r), m)  # type: ignore[arg-type]
            for g, r, m in zip(games, result, moves)]


def all_openings(plies: int) -> list[tuple[int, ...]]:
    """Every legal opening sequence of ``plies`` moves (7**plies for small plies)."""
    out: list[tuple[int, ...]] = [()]
    for _ in range(plies):
        out = [o + (c,) for o in out for c in range(WIDTH)]
    return out

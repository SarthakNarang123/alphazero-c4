"""Solver checked against a plain minimax (no pruning) on late positions."""

import random
from functools import lru_cache

import pytest

from c4az.board import N_CELLS, Board
from c4az.solver import Solver


@lru_cache(maxsize=None)
def brute_score(board: Board) -> int:
    """Exact score by full minimax, using the same score definition."""
    if board.is_full():
        return 0
    best = -N_CELLS
    for col in board.legal_moves():
        if board.is_winning_move(col):
            return (N_CELLS + 1 - board.moves) // 2
    for col in board.legal_moves():
        child = board.play(col)
        best = max(best, -brute_score(child))
    return best


def random_position(rng: random.Random, plies: int) -> Board | None:
    b = Board()
    while b.moves < plies:
        col = rng.choice(b.legal_moves())
        if b.is_winning_move(col):
            return None
        b = b.play(col)
    return b


@pytest.fixture(scope="module")
def solver() -> Solver:
    return Solver(tt_size=1_000_003)


@pytest.mark.parametrize("seed", range(40))
def test_matches_brute_force(solver, seed):
    rng = random.Random(seed)
    b = None
    while b is None:
        b = random_position(rng, 31)
    assert solver.solve(b) == brute_score(b)
    w = solver.solve(b, weak=True)  # only the sign is meaningful
    assert (w > 0) - (w < 0) == (brute_score(b) > 0) - (brute_score(b) < 0)


def test_analyze_consistent_with_solve(solver):
    rng = random.Random(99)
    b = None
    while b is None:
        b = random_position(rng, 30)
    scores = solver.analyze(b)
    assert max(s for s in scores if s is not None) == solver.solve(b)

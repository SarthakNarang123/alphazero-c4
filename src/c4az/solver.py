"""Perfect Connect Four solver (negamax + alpha-beta), compiled with numba.

This follows the design of Pascal Pons' tutorial solver
(http://blog.gamesolver.org/, https://github.com/PascalPons/connect4):

1. **Negamax with alpha-beta pruning.** The score of a position is from the
   point of view of the player to move.
2. **Score definition.** If the player to move can force a win with their
   ``k``-th stone, the score is ``22 - k`` (positive, larger = faster win).
   A forced loss is negative in the same way, a draw is 0. So the score range
   is ``[-18, 18]`` and an immediate win at ply ``n`` scores ``(43 - n) // 2``.
3. **Null-window iterative search** in :func:`solve`: we binary-search the
   score with windows ``[med, med+1]``, which prune far more than a full window.
4. **Transposition table** storing *upper bounds* (the fail-low ``alpha``
   value), indexed by ``key % size`` and storing only the low 32 bits of the
   49-bit key. Because ``size`` is an odd prime > 2^17, the pair
   ``(key mod size, key mod 2^32)`` determines ``key`` uniquely (Chinese
   remainder theorem), so there are no false hits.
5. **Move ordering**: center columns first, then by how many new winning
   cells (threats) the move creates.
6. **Anticipating losses**: :func:`_non_losing_moves` removes moves that
   allow the opponent an immediate win, and detects double threats.

All bitboard arithmetic is in ``np.uint64``. Mixing ``uint64`` with Python
``int`` in numba promotes to ``float64``, so every constant is cast first.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .board import BOARD_MASK, BOTTOM_MASK, H1, HEIGHT, N_CELLS, WIDTH, Board

MIN_SCORE = -(N_CELLS // 2) + 3  # -18
MAX_SCORE = (N_CELLS + 1) // 2 - 3  # 18

_U = np.uint64
U0 = _U(0)
U1 = _U(1)
UBOTTOM = _U(BOTTOM_MASK)
UBOARD = _U(BOARD_MASK)
COLUMN_ORDER = np.array([3, 2, 4, 1, 5, 0, 6], dtype=np.int64)


def _next_prime(n: int) -> int:
    def is_prime(k: int) -> bool:
        if k < 2 or k % 2 == 0:
            return k == 2
        i = 3
        while i * i <= k:
            if k % i == 0:
                return False
            i += 2
        return True

    while not is_prime(n):
        n += 1
    return n


TT_SIZE = _next_prime(1 << 23)  # 8388617 entries -> ~40 MB


# ---------------------------------------------------------------- bit helpers
@njit(cache=True, inline="always")
def _popcount(x):
    c = 0
    while x:
        x &= x - U1
        c += 1
    return c


@njit(cache=True, inline="always")
def _winning_cells(p, mask):
    """Empty cells completing a four for stones ``p`` (see board.winning_cells)."""
    r = (p << _U(1)) & (p << _U(2)) & (p << _U(3))
    for d in (_U(H1), _U(H1 - 1), _U(H1 + 1)):
        q = (p << d) & (p << (_U(2) * d))
        r |= q & (p << (_U(3) * d))
        r |= q & (p >> d)
        q = (p >> d) & (p >> (_U(2) * d))
        r |= q & (p >> (_U(3) * d))
        r |= q & (p << d)
    return r & (UBOARD ^ mask)


@njit(cache=True, inline="always")
def _possible(mask):
    """Bitmap of the playable cell (lowest empty) in every non-full column."""
    return (mask + UBOTTOM) & UBOARD


@njit(cache=True, inline="always")
def _column_mask(col):
    return ((U1 << _U(HEIGHT)) - U1) << (_U(col) * _U(H1))


@njit(cache=True)
def _can_win_next(position, mask):
    return (_winning_cells(position, mask) & _possible(mask)) != U0


@njit(cache=True)
def _non_losing_moves(position, mask):
    """Playable cells that do not hand the opponent an immediate win.

    Assumes the player to move cannot win immediately. Returns 0 if every
    move loses (e.g. the opponent has two immediate threats).
    """
    possible = _possible(mask)
    opp_win = _winning_cells(position ^ mask, mask)
    forced = possible & opp_win
    if forced:
        if forced & (forced - U1):  # more than one forced block: lost
            return U0
        possible = forced
    # Never play directly below a cell where the opponent would win.
    return possible & ~(opp_win >> U1)


# ---------------------------------------------------------------- search
@njit(cache=True)
def _negamax(position, mask, moves, alpha, beta, tt_keys, tt_vals, counter):
    """Score of a position where the player to move cannot win immediately.

    Returns a value v with the usual fail-hard/soft alpha-beta contract:
    if true <= alpha then v <= alpha; if true >= beta then v >= beta;
    otherwise v == true score.
    """
    counter[0] += 1
    nxt = _non_losing_moves(position, mask)
    if nxt == U0:  # every move loses next turn
        return -((N_CELLS - moves) // 2)
    if moves >= N_CELLS - 2:  # board fills up without a win
        return 0

    lo = -((N_CELLS - 2 - moves) // 2)  # opponent cannot win right after our move
    if alpha < lo:
        alpha = lo
        if alpha >= beta:
            return alpha

    hi = (N_CELLS - 1 - moves) // 2  # we cannot win right now
    key = position + mask
    idx = np.int64(key % _U(tt_keys.shape[0]))
    if tt_keys[idx] == np.uint32(key & _U(0xFFFFFFFF)) and tt_vals[idx] != 0:
        hi = np.int64(tt_vals[idx]) + MIN_SCORE - 1
    if beta > hi:
        beta = hi
        if alpha >= beta:
            return beta

    # Move ordering: center-first, then by number of threats created.
    cand = np.zeros(WIDTH, dtype=np.uint64)
    score = np.zeros(WIDTH, dtype=np.int64)
    n = 0
    for i in range(WIDTH):
        mv = nxt & _column_mask(COLUMN_ORDER[i])
        if mv:
            s = _popcount(_winning_cells(position | mv, mask | mv))
            # stable insertion sort, descending score
            j = n
            while j > 0 and score[j - 1] < s:
                cand[j] = cand[j - 1]
                score[j] = score[j - 1]
                j -= 1
            cand[j] = mv
            score[j] = s
            n += 1

    for i in range(n):
        mv = cand[i]
        # play(move): opponent becomes player to move
        p2 = position ^ mask
        m2 = mask | mv
        v = -_negamax(p2, m2, moves + 1, -beta, -alpha, tt_keys, tt_vals, counter)
        if v >= beta:
            return v
        if v > alpha:
            alpha = v

    tt_keys[idx] = np.uint32(key & _U(0xFFFFFFFF))
    tt_vals[idx] = np.uint8(alpha - MIN_SCORE + 1)
    return alpha


@njit(cache=True)
def _solve(position, mask, moves, weak, tt_keys, tt_vals, counter):
    if _can_win_next(position, mask):
        return (N_CELLS + 1 - moves) // 2
    lo = -((N_CELLS - moves) // 2)
    hi = (N_CELLS + 1 - moves) // 2
    if weak:
        lo = -1
        hi = 1
    while lo < hi:
        med = lo + (hi - lo) // 2
        # Bias the probe towards 0: small |score| windows are cheaper.
        if med <= 0 and lo // 2 < med:
            med = lo // 2
        elif med >= 0 and hi // 2 > med:
            med = hi // 2
        r = _negamax(position, mask, moves, med, med + 1, tt_keys, tt_vals, counter)
        if r <= med:
            hi = r
        else:
            lo = r
    return lo


class Solver:
    """Stateful solver holding a transposition table shared across calls.

    Example::

        s = Solver()
        s.solve(Board.from_moves("4453"))      # exact score
        s.analyze(Board.from_moves("44"))      # score of each column
    """

    def __init__(self, tt_size: int = TT_SIZE) -> None:
        self.tt_keys = np.zeros(tt_size, dtype=np.uint32)
        self.tt_vals = np.zeros(tt_size, dtype=np.uint8)
        self._counter = np.zeros(1, dtype=np.int64)

    @property
    def nodes(self) -> int:
        """Nodes explored since construction (or last :meth:`reset`)."""
        return int(self._counter[0])

    def reset(self) -> None:
        self.tt_keys[:] = 0
        self.tt_vals[:] = 0
        self._counter[0] = 0

    def solve(self, board: Board, weak: bool = False) -> int:
        """Exact score of ``board`` for the player to move.

        With ``weak=True`` only the sign is computed (-1 loss, 0 draw, +1 win),
        which is much faster.
        """
        if board.last_player_won():
            raise ValueError("game is already over")
        if board.is_full():
            return 0
        return int(
            _solve(_U(board.position), _U(board.mask), board.moves, weak,
                   self.tt_keys, self.tt_vals, self._counter)
        )

    def analyze(self, board: Board, weak: bool = False) -> list[int | None]:
        """Score of playing each column (None if the column is full).

        Score is from the point of view of the player to move in ``board``.
        """
        out: list[int | None] = []
        for c in range(WIDTH):
            if not board.can_play(c):
                out.append(None)
            elif board.is_winning_move(c):
                out.append(1 if weak else (N_CELLS + 1 - board.moves) // 2)
            else:
                child = board.play(c)
                out.append(-self.solve(child, weak=weak) if not child.is_full() else 0)
        return out

    def best_moves(self, board: Board) -> list[int]:
        """All columns achieving the maximum (exact) score."""
        scores = self.analyze(board)
        best = max(s for s in scores if s is not None)
        return [c for c, s in enumerate(scores) if s == best]

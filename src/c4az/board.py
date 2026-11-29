"""Bitboard Connect Four engine.

Layout (same as Pascal Pons' solver tutorial, http://blog.gamesolver.org/):
the 7x6 board is stored in a 64-bit integer, one *column* per 7 bits.
Bit ``col * 7 + row`` is the cell at column ``col`` (0 = left) and row ``row``
(0 = bottom). The 7th bit of every column (row 6) is always empty; it acts as a
separator so that shifting by 1/6/7/8 never wraps a line of four across two
columns.

::

     6 13 20 27 34 41 48   <- sentinel row, always 0
     5 12 19 26 33 40 47
     4 11 18 25 32 39 46
     3 10 17 24 31 38 45
     2  9 16 23 30 37 44
     1  8 15 22 29 36 43
     0  7 14 21 28 35 42   <- bottom row

A position is two numbers:

* ``mask``     - 1 for every occupied cell (either player),
* ``position`` - 1 for every cell owned by the *player to move*.

Storing the side-to-move's stones (instead of "red" / "yellow") makes every
function symmetric: after a move we just flip ``position ^= mask`` so the new
player to move sees their own stones. ``position + mask`` is a unique key for
the position (used by the solver's transposition table).

This module uses plain Python ``int`` and is what MCTS / self-play use. The
solver (``solver.py``) re-implements the same few bit tricks with numba
``uint64`` for speed; tests check that both agree.
"""

from __future__ import annotations

from dataclasses import dataclass

WIDTH = 7
HEIGHT = 6
H1 = HEIGHT + 1  # bits per column, including the sentinel
N_CELLS = WIDTH * HEIGHT

# One bit at the bottom of each column: bits 0, 7, 14, ..., 42.
BOTTOM_MASK = sum(1 << (c * H1) for c in range(WIDTH))
# All 42 playable cells.
BOARD_MASK = BOTTOM_MASK * ((1 << HEIGHT) - 1)


def bottom_mask_col(col: int) -> int:
    """Bit of the bottom cell of ``col``."""
    return 1 << (col * H1)


def top_mask_col(col: int) -> int:
    """Bit of the top playable cell (row 5) of ``col``."""
    return 1 << (HEIGHT - 1 + col * H1)


def column_mask(col: int) -> int:
    """All six playable bits of ``col``."""
    return ((1 << HEIGHT) - 1) << (col * H1)


def has_four(bits: int) -> bool:
    """Return True if ``bits`` contains four aligned stones.

    For each direction ``d`` (1 = vertical, 7 = horizontal, 6 and 8 =
    diagonals), ``m = bits & (bits >> d)`` marks stones that have a neighbour
    in direction ``d``; ``m & (m >> 2d)`` then marks the start of a run of four.
    """
    for d in (1, H1, H1 - 1, H1 + 1):
        m = bits & (bits >> d)
        if m & (m >> (2 * d)):
            return True
    return False


def winning_cells(position: int, mask: int) -> int:
    """Bitmap of *empty* cells that would complete a four for ``position``.

    Direct port of Pons' ``compute_winning_position``: for each direction we
    look for patterns ``xxx_``, ``_xxx``, ``xx_x`` and ``x_xx``. The result may
    include cells that are not yet playable (floating); callers intersect it
    with the playable cells when they need immediate threats.
    """
    p = position
    # vertical: only ___x on top of three stones is possible
    r = (p << 1) & (p << 2) & (p << 3)

    # horizontal (d=7) and the two diagonals (d=6, d=8). A bit set in
    # ``p << k*d`` means "there is a stone k steps *before* this cell along d";
    # ``p >> k*d`` means "k steps *after*". An empty cell wins if it has
    # 3 stones before it, 2 before + 1 after, 1 before + 2 after, or 3 after.
    for d in (H1, H1 - 1, H1 + 1):
        q = (p << d) & (p << 2 * d)       # 2 stones just before the cell
        r |= q & (p << 3 * d)             # 3 before
        r |= q & (p >> d)                 # 2 before + 1 after
        q = (p >> d) & (p >> 2 * d)       # 2 stones just after the cell
        r |= q & (p >> 3 * d)             # 3 after
        r |= q & (p << d)                 # 1 before + 2 after

    return r & (BOARD_MASK ^ mask)


@dataclass(frozen=True, slots=True)
class Board:
    """Immutable Connect Four position.

    Attributes:
        position: stones of the player to move.
        mask: all stones.
        moves: number of stones on the board (ply count).
    """

    position: int = 0
    mask: int = 0
    moves: int = 0

    # ------------------------------------------------------------------ basics
    @property
    def key(self) -> int:
        """Unique 49-bit key of the position (Pons' ``position + mask``)."""
        return self.position + self.mask

    def can_play(self, col: int) -> bool:
        """True if column ``col`` is not full."""
        return (self.mask & top_mask_col(col)) == 0

    def legal_moves(self) -> list[int]:
        """Columns that are not full, left to right."""
        return [c for c in range(WIDTH) if self.can_play(c)]

    def play(self, col: int) -> "Board":
        """Return the position after the player to move drops a stone in ``col``.

        ``mask + bottom_mask_col(col)`` adds one at the lowest set bit of the
        column's run of occupied cells, i.e. carries into the first empty cell.
        """
        new_mask = self.mask | (self.mask + bottom_mask_col(col))
        # The new player-to-move owns exactly the stones the old one did *not*.
        return Board(self.position ^ self.mask, new_mask, self.moves + 1)

    def is_winning_move(self, col: int) -> bool:
        """True if playing ``col`` makes four in a row for the player to move."""
        new_stone = (self.mask + bottom_mask_col(col)) & column_mask(col)
        return has_four(self.position | new_stone)

    def last_player_won(self) -> bool:
        """True if the player who just moved has four in a row."""
        return has_four(self.position ^ self.mask)

    def is_full(self) -> bool:
        return self.moves == N_CELLS

    # -------------------------------------------------------------- helpers
    def opponent_stones(self) -> int:
        return self.position ^ self.mask

    def mirror(self) -> "Board":
        """Left-right mirrored position (Connect Four is symmetric)."""
        return Board(mirror_bits(self.position), mirror_bits(self.mask), self.moves)

    @staticmethod
    def from_moves(seq: str | list[int], one_based: bool = True) -> "Board":
        """Build a position from a move sequence.

        ``seq`` like ``"4453"`` uses Pons' convention (columns 1..7) when
        ``one_based`` is True. Raises ``ValueError`` on an illegal move or on a
        move played after the game is already won.
        """
        cols = [int(ch) for ch in seq] if isinstance(seq, str) else list(seq)
        b = Board()
        for i, c in enumerate(cols):
            col = c - 1 if one_based else c
            if not (0 <= col < WIDTH) or not b.can_play(col):
                raise ValueError(f"illegal move {c} at ply {i}")
            if b.is_winning_move(col) and i != len(cols) - 1:
                raise ValueError(f"game already won at ply {i}")
            b = b.play(col)
        return b

    def cell(self, col: int, row: int) -> int:
        """0 empty, 1 player to move, 2 opponent."""
        bit = 1 << (col * H1 + row)
        if not self.mask & bit:
            return 0
        return 1 if self.position & bit else 2

    def __str__(self) -> str:
        # 'X' is the first player, 'O' the second, independent of side to move.
        first_to_move = self.moves % 2 == 0
        rows = []
        for row in range(HEIGHT - 1, -1, -1):
            line = []
            for col in range(WIDTH):
                v = self.cell(col, row)
                if v == 0:
                    line.append(".")
                else:
                    mine = v == 1
                    line.append("X" if mine == first_to_move else "O")
            rows.append(" ".join(line))
        rows.append(" ".join(str(c + 1) for c in range(WIDTH)))
        return "\n".join(rows)


def mirror_bits(bits: int) -> int:
    """Mirror a bitboard left-right (column c -> column 6 - c)."""
    out = 0
    col_bits = (1 << H1) - 1
    for c in range(WIDTH):
        out |= ((bits >> (c * H1)) & col_bits) << ((WIDTH - 1 - c) * H1)
    return out

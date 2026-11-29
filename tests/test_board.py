"""Tests for the bitboard engine against a naive 2-D array reference."""

import random

import pytest

from c4az.board import HEIGHT, WIDTH, Board, has_four, mirror_bits, winning_cells


# ------------------------------------------------------------ naive reference
def grid_of(board: Board) -> list[list[int]]:
    """grid[col][row]: 0 empty, 1 player to move, 2 opponent."""
    return [[board.cell(c, r) for r in range(HEIGHT)] for c in range(WIDTH)]


def naive_four(grid, who) -> bool:
    for c in range(WIDTH):
        for r in range(HEIGHT):
            for dc, dr in ((1, 0), (0, 1), (1, 1), (1, -1)):
                ok = True
                for k in range(4):
                    cc, rr = c + k * dc, r + k * dr
                    if not (0 <= cc < WIDTH and 0 <= rr < HEIGHT) or grid[cc][rr] != who:
                        ok = False
                        break
                if ok:
                    return True
    return False


def naive_winning_cells(grid, who) -> set[tuple[int, int]]:
    out = set()
    for c in range(WIDTH):
        for r in range(HEIGHT):
            if grid[c][r] == 0:
                grid[c][r] = who
                if naive_four(grid, who):
                    out.add((c, r))
                grid[c][r] = 0
    return out


def random_game(rng: random.Random):
    """Yield every position of one random game (stops before a won position)."""
    b = Board()
    yield b
    while not b.is_full():
        col = rng.choice(b.legal_moves())
        if b.is_winning_move(col):
            return
        b = b.play(col)
        yield b


# ------------------------------------------------------------------- tests
def test_empty_board():
    b = Board()
    assert b.legal_moves() == list(range(7))
    assert b.moves == 0 and not b.last_player_won()


def test_vertical_and_horizontal_wins():
    b = Board.from_moves("121212")  # X stacks in col 1, O in col 2
    assert b.is_winning_move(0)
    assert not b.is_winning_move(1)
    b = Board.from_moves("112233")
    assert b.is_winning_move(3)  # X completes 1-2-3-4 on the bottom row


def test_diagonal_win():
    # X: a1 b2 c3 (+ d1, g1), O supplies the stones underneath; X then plays d4.
    b = Board.from_moves("1223433474")
    assert b.moves % 2 == 0  # X to move
    assert b.is_winning_move(3)
    assert b.play(3).last_player_won()
    assert not any(b.is_winning_move(c) for c in (0, 1, 2, 4, 5, 6))


def test_play_fills_column_and_rejects_overflow():
    b = Board.from_moves("444444")
    assert not b.can_play(3)
    with pytest.raises(ValueError):
        Board.from_moves("4444444")


def test_from_moves_rejects_play_after_win():
    with pytest.raises(ValueError):
        Board.from_moves("12121212")  # X won at ply 7


@pytest.mark.parametrize("seed", range(20))
def test_against_naive_reference(seed):
    rng = random.Random(seed)
    for b in random_game(rng):
        grid = grid_of(b)
        # stone count and side to move
        assert sum(v != 0 for col in grid for v in col) == b.moves
        assert bin(b.mask).count("1") == b.moves
        # no four for either side in a non-terminal position
        assert not naive_four(grid, 1) and not naive_four(grid, 2)
        # winning cells match the naive scan, for both players
        mine = {(c, r) for c in range(WIDTH) for r in range(HEIGHT)
                if winning_cells(b.position, b.mask) >> (c * 7 + r) & 1}
        theirs = {(c, r) for c in range(WIDTH) for r in range(HEIGHT)
                  if winning_cells(b.opponent_stones(), b.mask) >> (c * 7 + r) & 1}
        assert mine == naive_winning_cells(grid, 1)
        assert theirs == naive_winning_cells(grid, 2)
        # is_winning_move agrees with playing and checking
        for col in b.legal_moves():
            assert b.is_winning_move(col) == b.play(col).last_player_won()


def test_mirror_is_involution_and_preserves_wins():
    rng = random.Random(123)
    for b in random_game(rng):
        m = b.mirror()
        assert m.mirror() == b
        assert has_four(mirror_bits(b.position)) == has_four(b.position)
        for col in b.legal_moves():
            assert b.is_winning_move(col) == m.is_winning_move(WIDTH - 1 - col)


def test_key_is_unique_on_random_positions():
    rng = random.Random(7)
    seen: dict[int, tuple[int, int]] = {}
    for _ in range(200):
        for b in random_game(rng):
            prev = seen.setdefault(b.key, (b.position, b.mask))
            assert prev == (b.position, b.mask)

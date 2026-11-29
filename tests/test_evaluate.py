"""Tests for Elo fitting and move-accuracy scoring."""

import numpy as np

from c4az.evaluate import fit_elo, move_accuracy


def test_fit_elo_recovers_synthetic_ratings():
    true = {"a": 0.0, "b": 200.0, "c": 500.0}
    rng = np.random.default_rng(0)
    games = []
    for x in true:
        for y in true:
            if x < y:
                p = 1 / (1 + 10 ** ((true[y] - true[x]) / 400))
                games += [(x, y, float(rng.random() < p)) for _ in range(3000)]
    est = fit_elo(list(true), games, anchor="a")
    assert est["a"] == 0.0
    assert abs(est["b"] - 200) < 30 and abs(est["c"] - 500) < 40


def test_draws_count_half():
    est = fit_elo(["a", "b"], [("a", "b", 0.5)] * 100, anchor="a")
    assert abs(est["b"]) < 1e-3


def test_move_accuracy():
    scores = [[1, 3, None, -2, 3, 0, 0], [-1, -1, -3, 0, -1, -1, -1]]
    acc = move_accuracy([1, 0], scores)  # optimal; then a losing move where a draw existed
    assert acc["optimal"] == 0.5 and acc["value_preserving"] == 0.5
    acc = move_accuracy([0, 3], scores)  # winning but slower win; optimal draw
    assert acc["optimal"] == 0.5 and acc["value_preserving"] == 1.0

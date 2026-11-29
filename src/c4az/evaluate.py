"""Evaluation helpers: Bradley-Terry Elo fitting and solver move accuracy."""

from __future__ import annotations

import json

import numpy as np
from scipy.optimize import minimize

from .board import Board

ELO_SCALE = 400.0 / np.log(10.0)  # Elo points per natural-log unit of odds


# ----------------------------------------------------------------------- Elo
def fit_elo(names: list[str], games: list[tuple[str, str, float]], anchor: str,
            prior_sd: float = 1000.0) -> dict[str, float]:
    """Maximum-likelihood Elo ratings from game results.

    Model: P(i beats j) = 1 / (1 + 10^((R_j - R_i)/400)); a draw counts as half
    a win for each side (the usual Elo convention). ``games`` holds
    ``(player_a, player_b, score_a)`` with score in {0, 0.5, 1}. A very weak
    Gaussian prior (sd ``prior_sd`` Elo) keeps ratings finite when a player
    wins or loses every game; ``anchor`` is fixed at 0.
    """
    idx = {n: i for i, n in enumerate(names)}
    a = np.array([idx[g[0]] for g in games])
    b = np.array([idx[g[1]] for g in games])
    s = np.array([g[2] for g in games], float)
    k = idx[anchor]

    def nll(x):
        r = np.insert(x, k, 0.0) / ELO_SCALE
        d = r[a] - r[b]
        # -[s log sigma(d) + (1-s) log sigma(-d)]
        ll = s * -np.logaddexp(0, -d) + (1 - s) * -np.logaddexp(0, d)
        return -ll.sum() + 0.5 * np.sum((x / prior_sd) ** 2)

    x0 = np.zeros(len(names) - 1)
    res = minimize(nll, x0, method="L-BFGS-B")
    r = np.insert(res.x, k, 0.0)
    return {n: float(r[i]) for n, i in idx.items()}


def bootstrap_elo(names, games, anchor, n_boot: int = 200, seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% percentile intervals by resampling games with replacement."""
    rng = np.random.default_rng(seed)
    samples = {n: [] for n in names}
    for _ in range(n_boot):
        pick = rng.integers(0, len(games), len(games))
        r = fit_elo(names, [games[i] for i in pick], anchor)
        for n in names:
            samples[n].append(r[n])
    return {n: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for n, v in samples.items()}


# ----------------------------------------------------------- move accuracy
def load_positions(path: str) -> list[tuple[Board, list[int | None]]]:
    out = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            out.append((Board.from_moves(d["moves"], one_based=False), d["scores"]))
    return out


def sign(x: int) -> int:
    return (x > 0) - (x < 0)


def move_accuracy(chosen: list[int], scores: list[list[int | None]]) -> dict[str, float]:
    """Fraction of positions where the chosen move is

    * ``optimal``: has the maximum exact score (fastest win / slowest loss);
    * ``value_preserving``: keeps the game-theoretic outcome (win/draw/loss),
      i.e. has the same sign as the best score. This is the usual
      "does not blunder" criterion.
    """
    opt = vp = 0
    for c, sc in zip(chosen, scores):
        best = max(s for s in sc if s is not None)
        s = sc[c]
        assert s is not None, "illegal move chosen"
        opt += s == best
        vp += sign(s) == sign(best)
    n = len(chosen)
    return {"optimal": opt / n, "value_preserving": vp / n, "n": n}

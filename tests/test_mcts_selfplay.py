"""Tests for MCTS, self-play bookkeeping, the replay buffer and the arena."""

import numpy as np
import torch

from c4az.board import WIDTH, Board
from c4az.mcts import MCTS, rollout_evaluator
from c4az.net import NetConfig, PolicyValueNet, encode
from c4az.players import MCTSPlayer, RandomPlayer, SolverPlayer, all_openings, play_games
from c4az.selfplay import SelfPlayConfig, play_selfplay_games
from c4az.train import ReplayBuffer


def uniform_evaluator(boards):
    """Uniform priors, value 0: MCTS must find tactics from terminal nodes alone."""
    pri = np.array([[b.can_play(c) for c in range(WIDTH)] for b in boards], float)
    return pri / pri.sum(1, keepdims=True), np.zeros(len(boards))


def test_mcts_takes_immediate_win():
    b = Board.from_moves("121212")  # X to move, col 1 wins
    visits = MCTS(uniform_evaluator, n_sims=200).search([b])[0]
    assert int(np.argmax(visits)) == 0


def test_mcts_blocks_immediate_threat():
    b = Board.from_moves("15151")  # X has a1 a2 a3; O to move must block col 1
    visits = MCTS(uniform_evaluator, n_sims=400).search([b])[0]
    assert int(np.argmax(visits)) == 0


def test_batched_search_shapes_and_counts():
    boards = [Board(), Board.from_moves("44"), Board.from_moves("1234")]
    visits = MCTS(uniform_evaluator, n_sims=50).search(boards, add_noise=True)
    assert visits.shape == (3, WIDTH)
    assert np.all(visits.sum(1) == 50)


def test_encode_planes():
    b = Board.from_moves("4")  # X at d1, O to move
    x = encode([b])[0]
    assert x[0].sum() == 0 and x[1].sum() == 1 and x[1, 0, 3] == 1


def test_selfplay_targets_consistent():
    net = PolicyValueNet(NetConfig(16, 1))
    ex, lengths = play_selfplay_games(net.predict, 4, SelfPlayConfig(n_sims=8), seed=1)
    assert len(ex) == sum(lengths)
    for p, m, pi, z in ex:
        assert abs(pi.sum() - 1) < 1e-5 and z in (-1.0, 0.0, 1.0)
        b = Board(p, m, bin(m).count("1"))
        assert all(pi[c] == 0 for c in range(WIDTH) if not b.can_play(c))
    # within one game, z alternates sign between consecutive positions
    first_game = ex[: lengths[0]]
    zs = [z for *_, z in first_game]
    assert all(zs[i] == -zs[i + 1] for i in range(len(zs) - 1))
    # the final position's mover is the winner (or draw)
    assert zs[-1] in (1.0, 0.0)


def test_replay_buffer_roundtrip_and_mirror(tmp_path):
    buf = ReplayBuffer(5)
    b = Board.from_moves("1")
    pi = np.array([1, 0, 0, 0, 0, 0, 0], np.float32)
    buf.add([(b.position, b.mask, pi, 1.0)] * 7)
    assert buf.size == 5 and buf.total_added == 7
    path = str(tmp_path / "buf.npz")
    buf.save(path)
    buf2 = ReplayBuffer.load(path, 5)
    assert buf2.size == 5 and buf2.head == buf.head
    x, p, z = buf2.sample(64, np.random.default_rng(0))
    # mirrored samples have the stone in col 7 and pi on col 7
    for xi, pi_i in zip(x, p):
        col = int(torch.nonzero(xi[1, 0])[0])
        assert int(torch.argmax(pi_i)) == col and col in (0, 6)


def test_solver_player_converts_won_positions():
    """From late openings, the solver side must win whenever theory says it can."""
    rng = np.random.default_rng(3)
    openings = []
    while len(openings) < 4:
        b, seq = Board(), []
        while len(seq) < 16:
            c = int(rng.choice(b.legal_moves()))
            if b.is_winning_move(c):
                break
            b, seq = b.play(c), seq + [c]
        if len(seq) == 16:
            openings.append(tuple(seq))
    solver = SolverPlayer()
    recs = play_games(solver, RandomPlayer(0), openings)
    for r in recs:
        b = Board.from_moves(list(r.opening), one_based=False)
        value = solver.solver.solve(b)  # for the side to move after the opening
        solver_to_move = r.first == "solver"
        solver_value = value if solver_to_move else -value
        if solver_value > 0:
            assert r.result == 1.0
        if solver_value >= 0:
            assert r.result >= 0.0


def test_rollout_mcts_beats_random():
    recs = play_games(MCTSPlayer("uct", rollout_evaluator(np.random.default_rng(0)), 200),
                      RandomPlayer(1), all_openings(1))
    score = np.mean([r.result for r in recs])
    assert score > 0.8

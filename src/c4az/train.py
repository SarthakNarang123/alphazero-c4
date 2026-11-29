"""AlphaZero training loop: self-play -> replay buffer -> SGD, with resume.

One *iteration*:
1. ``n_workers`` processes each load the latest network and play
   ``games_per_worker`` self-play games (see selfplay.py).
2. New positions go into a FIFO replay buffer of the most recent positions.
3. The network is trained for ``steps`` minibatches sampled uniformly from the
   buffer, with random left-right mirroring as data augmentation.
4. Network, optimizer, buffer and a log line are written to ``run_dir``.
   Every ``keep_every`` iterations a frozen copy ``iter_XXXX.pt`` is kept for
   the Elo ladder.

Killing the process at any point loses at most the current iteration;
running the same command again resumes from ``latest.pt``.

Loss (AlphaZero): ``(z - v)^2 - pi . log p + weight decay`` (via AdamW).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .board import WIDTH, Board, mirror_bits
from .net import NetConfig, PolicyValueNet, encode, load_net, save_net
from .selfplay import SelfPlayConfig, play_selfplay_games


@dataclass
class TrainConfig:
    run_dir: str = "checkpoints/main"
    iterations: int = 60
    n_workers: int = 3
    games_per_worker: int = 32
    buffer_size: int = 150_000
    batch_size: int = 256
    sample_reuse: float = 4.0  # avg times each *new* position is sampled
    lr: float = 1e-3
    weight_decay: float = 1e-4
    train_threads: int = 3
    keep_every: int = 5
    seed: int = 0
    net: NetConfig = field(default_factory=NetConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)


# ------------------------------------------------------------------ buffer
class ReplayBuffer:
    """Fixed-capacity FIFO of (position, mask, pi, z) stored as numpy arrays."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.pos = np.zeros(capacity, dtype=np.uint64)
        self.mask = np.zeros(capacity, dtype=np.uint64)
        self.pi = np.zeros((capacity, WIDTH), dtype=np.float32)
        self.z = np.zeros(capacity, dtype=np.float32)
        self.size = 0
        self.head = 0  # next write index
        self.total_added = 0

    def add(self, examples) -> None:
        for p, m, pi, z in examples:
            self.pos[self.head], self.mask[self.head] = p, m
            self.pi[self.head], self.z[self.head] = pi, z
            self.head = (self.head + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)
            self.total_added += 1

    def sample(self, n: int, rng: np.random.Generator):
        """Random minibatch as tensors, each sample mirrored with prob 1/2."""
        idx = rng.integers(0, self.size, n)
        flip = rng.random(n) < 0.5
        boards = []
        for i, f in zip(idx, flip):
            p, m = int(self.pos[i]), int(self.mask[i])
            if f:
                p, m = mirror_bits(p), mirror_bits(m)
            boards.append(Board(p, m, bin(m).count("1")))
        pi = self.pi[idx].copy()
        pi[flip] = pi[flip][:, ::-1]
        return (torch.from_numpy(encode(boards)), torch.from_numpy(pi),
                torch.from_numpy(self.z[idx].copy()))

    def save(self, path: str) -> None:
        np.savez(path, pos=self.pos[: self.size], mask=self.mask[: self.size],
                 pi=self.pi[: self.size], z=self.z[: self.size],
                 meta=np.array([self.head, self.total_added]))

    @classmethod
    def load(cls, path: str, capacity: int) -> "ReplayBuffer":
        d = np.load(path)
        buf = cls(capacity)
        n = len(d["z"])
        buf.pos[:n], buf.mask[:n], buf.pi[:n], buf.z[:n] = d["pos"], d["mask"], d["pi"], d["z"]
        buf.size = n
        buf.head, buf.total_added = (int(x) for x in d["meta"])
        return buf


# ------------------------------------------------------------------ workers
def _selfplay_worker(args):
    """Runs in a child process: load net, play games, return examples."""
    net_path, n_games, sp_cfg, seed = args
    torch.set_num_threads(1)
    net, _ = load_net(net_path)
    return play_selfplay_games(net.predict, n_games, SelfPlayConfig(**sp_cfg), seed=seed)


def train_step(net, opt, x, pi, z) -> dict[str, float]:
    net.train()
    logits, v = net(x)
    v_loss = F.mse_loss(v, z)
    p_loss = -(pi * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
    loss = v_loss + p_loss
    opt.zero_grad()
    loss.backward()
    opt.step()
    return {"loss": loss.item(), "v_loss": v_loss.item(), "p_loss": p_loss.item()}


def run(cfg: TrainConfig) -> None:
    os.makedirs(cfg.run_dir, exist_ok=True)
    latest = os.path.join(cfg.run_dir, "latest.pt")
    buf_path = os.path.join(cfg.run_dir, "buffer.npz")
    log_path = os.path.join(cfg.run_dir, "log.jsonl")
    torch.set_num_threads(cfg.train_threads)

    net = PolicyValueNet(cfg.net)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    start = 0
    if os.path.exists(latest):
        net, ck = load_net(latest)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        opt.load_state_dict(ck["opt"])
        start = ck["iteration"]
        buf = ReplayBuffer.load(buf_path, cfg.buffer_size)
        print(f"resumed at iteration {start}, buffer {buf.size}", flush=True)
    else:
        buf = ReplayBuffer(cfg.buffer_size)
        torch.manual_seed(cfg.seed)
        save_net(net, latest, opt=opt.state_dict(), iteration=0, config=asdict(cfg))
        save_net(net, os.path.join(cfg.run_dir, "iter_0000.pt"), iteration=0)
    rng = np.random.default_rng(cfg.seed + start)

    ctx = mp.get_context("spawn")
    with ctx.Pool(cfg.n_workers) as pool:
        for it in range(start + 1, cfg.iterations + 1):
            t0 = time.time()
            jobs = [(latest, cfg.games_per_worker, asdict(cfg.selfplay), cfg.seed * 100_003 + it * 97 + w)
                    for w in range(cfg.n_workers)]
            results = pool.map(_selfplay_worker, jobs)
            n_new, lengths = 0, []
            for ex, ln in results:
                buf.add(ex)
                n_new += len(ex)
                lengths += ln
            t_play = time.time() - t0

            steps = max(1, int(n_new * cfg.sample_reuse / cfg.batch_size))
            stats = []
            for _ in range(steps):
                stats.append(train_step(net, opt, *buf.sample(cfg.batch_size, rng)))
            mean = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}

            save_net(net, latest + ".tmp", opt=opt.state_dict(), iteration=it, config=asdict(cfg))
            buf.save(buf_path + ".tmp.npz")
            os.replace(buf_path + ".tmp.npz", buf_path)
            os.replace(latest + ".tmp", latest)  # atomic: latest is never half-written
            if it % cfg.keep_every == 0:
                save_net(net, os.path.join(cfg.run_dir, f"iter_{it:04d}.pt"), iteration=it)

            line = {"iteration": it, "games": len(lengths), "positions": n_new,
                    "buffer": buf.size, "total_positions": buf.total_added,
                    "mean_len": float(np.mean(lengths)), "steps": steps,
                    "t_selfplay": round(t_play, 1), "t_total": round(time.time() - t0, 1), **mean}
            with open(log_path, "a") as f:
                f.write(json.dumps(line) + "\n")
            print(json.dumps(line), flush=True)

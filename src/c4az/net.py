"""Small residual policy/value network (AlphaZero-style) for Connect Four.

Input: 2 planes of shape 6x7 from the point of view of the player to move:
plane 0 = own stones, plane 1 = opponent stones. Because the net always sees
"me vs them" it needs no side-to-move plane.

Output: policy logits over the 7 columns and a scalar value in [-1, 1]
(expected game result for the player to move).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .board import H1, HEIGHT, WIDTH, Board

# Bit index of cell (row, col) for row-major (row 0 = bottom) unpacking.
_BIT_INDEX = np.array([[c * H1 + r for c in range(WIDTH)] for r in range(HEIGHT)], dtype=np.uint64)


def encode(boards: list[Board]) -> np.ndarray:
    """Encode boards as float32 array of shape (N, 2, 6, 7)."""
    pos = np.array([b.position for b in boards], dtype=np.uint64)
    opp = np.array([b.position ^ b.mask for b in boards], dtype=np.uint64)
    planes = np.stack([pos, opp], axis=1)  # (N, 2)
    bits = (planes[:, :, None, None] >> _BIT_INDEX) & np.uint64(1)
    return bits.astype(np.float32)


@dataclass(frozen=True)
class NetConfig:
    channels: int = 64
    blocks: int = 5


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class PolicyValueNet(nn.Module):
    """conv stem -> ``blocks`` residual blocks -> policy head + value head."""

    def __init__(self, cfg: NetConfig = NetConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        ch = cfg.channels
        self.stem = nn.Sequential(nn.Conv2d(2, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(ch) for _ in range(cfg.blocks)])
        n = HEIGHT * WIDTH
        self.p_conv = nn.Sequential(nn.Conv2d(ch, 2, 1, bias=False), nn.BatchNorm2d(2), nn.ReLU())
        self.p_fc = nn.Linear(2 * n, WIDTH)
        self.v_conv = nn.Sequential(nn.Conv2d(ch, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU())
        self.v_fc = nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(self.stem(x))
        logits = self.p_fc(self.p_conv(h).flatten(1))
        value = torch.tanh(self.v_fc(self.v_conv(h).flatten(1))).squeeze(1)
        return logits, value

    @torch.no_grad()
    def predict(self, boards: list[Board]) -> tuple[np.ndarray, np.ndarray]:
        """Masked softmax priors (N, 7) and values (N,) for a batch of boards."""
        self.eval()
        x = torch.from_numpy(encode(boards))
        logits, value = self(x)
        logits = logits.numpy()
        legal = np.array([[b.can_play(c) for c in range(WIDTH)] for b in boards])
        logits = np.where(legal, logits, -np.inf)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        return p, value.numpy()


def n_params(net: nn.Module) -> int:
    return sum(p.numel() for p in net.parameters())


def save_net(net: PolicyValueNet, path: str, **extra) -> None:
    torch.save({"cfg": asdict(net.cfg), "state": net.state_dict(), **extra}, path)


def load_net(path: str) -> tuple[PolicyValueNet, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = PolicyValueNet(NetConfig(**ck["cfg"]))
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck

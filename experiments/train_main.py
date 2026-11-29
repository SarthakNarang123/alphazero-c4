"""Main training run: 64-channel x 5-block ResNet, 80 sims/move, 3 workers.

Resumable: re-run the same command after an interruption.
    python experiments/train_main.py            # main run
    python experiments/train_main.py --small    # net-size ablation (32ch x 3 blocks)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from c4az.net import NetConfig  # noqa: E402
from c4az.selfplay import SelfPlayConfig  # noqa: E402
from c4az.train import TrainConfig, run  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--iterations", type=int, default=40)
    args = ap.parse_args()
    if args.small:
        cfg = TrainConfig(run_dir="checkpoints/small", iterations=args.iterations,
                          net=NetConfig(channels=32, blocks=3))
    else:
        cfg = TrainConfig(run_dir="checkpoints/main", iterations=args.iterations,
                          net=NetConfig(channels=64, blocks=5))
    cfg.games_per_worker = 64
    cfg.buffer_size = 100_000
    cfg.sample_reuse = 6.0
    cfg.selfplay = SelfPlayConfig(n_sims=80, c_puct=2.0, dirichlet_alpha=1.0,
                                  noise_eps=0.25, temp_moves=10)
    run(cfg)

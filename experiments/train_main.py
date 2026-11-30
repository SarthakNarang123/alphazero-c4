"""Training runs: 64-channel x 5-block ResNet, 80 sims/move, 3 workers.

Resumable: re-run the same command after an interruption.
    python experiments/train_main.py                                  # main run (40 it)
    python experiments/train_main.py --small --iterations 15          # ablation: 32ch x 3 blocks
    python experiments/train_main.py --no-noise --iterations 15       # ablation: no Dirichlet noise
    python experiments/train_main.py --seed 1 --iterations 15         # replicate of main (seed 1)
Ablation runs differ from the main run in exactly one setting (plus run_dir).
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
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=40)
    args = ap.parse_args()
    name = "small" if args.small else "nonoise" if args.no_noise else "main"
    if args.seed:
        name += f"_seed{args.seed}"
    net = NetConfig(channels=32, blocks=3) if args.small else NetConfig(channels=64, blocks=5)
    cfg = TrainConfig(run_dir=f"checkpoints/{name}", iterations=args.iterations, net=net, seed=args.seed)
    cfg.games_per_worker = 64
    cfg.buffer_size = 100_000
    cfg.sample_reuse = 6.0
    cfg.selfplay = SelfPlayConfig(n_sims=80, c_puct=2.0, dirichlet_alpha=1.0,
                                  noise_eps=0.0 if args.no_noise else 0.25, temp_moves=10)
    run(cfg)

#!/usr/bin/env bash
# Phase-2 ablation training runs, one after another (each uses 3 worker processes).
# Every run is resumable: re-running this script skips finished iterations.
set -e
cd "$(dirname "$0")/.."
python experiments/train_main.py --small --iterations 15
python experiments/train_main.py --no-noise --iterations 15
python experiments/train_main.py --seed 1 --iterations 15

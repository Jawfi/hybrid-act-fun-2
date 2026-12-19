"""Train one (dataset, method, seed) run with the common protocol.

Usage:
    python scripts/train_run.py --method hybrid_learnable --seed 0 --out-dir runs
    python scripts/train_run.py --method sigmoid --seed 0 --epochs 3 --out-dir runs_check   # short check
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_activation.config import CONFIG
from hybrid_activation.data import prepare_datasets
from hybrid_activation.models import METHODS
from hybrid_activation.runner import run_training


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="MNIST")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", type=int, required=True, choices=CONFIG["training_seeds"])
    parser.add_argument("--epochs", type=int, default=None, help="default: protocol value (50)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-dir", default="results/splits")
    parser.add_argument("--out-dir", default="runs")
    args = parser.parse_args()

    datasets = prepare_datasets(args.data_dir, args.split_dir, names=[args.dataset])
    run_dir, summary = run_training(
        datasets, args.dataset, args.method, args.seed, args.out_dir, epochs=args.epochs
    )
    print("Run folder:", run_dir)
    print(summary)


if __name__ == "__main__":
    main()

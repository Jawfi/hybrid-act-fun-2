"""Run all (method, seed) combinations sequentially; existing run folders are skipped.

Usage:
    python scripts/run_all.py --out-dir runs
    python scripts/run_all.py --out-dir runs --methods sigmoid hybrid_learnable --seeds 0 1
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
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=CONFIG["training_seeds"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-dir", default="results/splits")
    parser.add_argument("--out-dir", default="runs")
    args = parser.parse_args()

    datasets = prepare_datasets(args.data_dir, args.split_dir, names=[args.dataset])

    for seed in args.seeds:
        for method in args.methods:
            target = Path(args.out_dir) / f"{args.dataset}_{method}_seed{seed}"
            if target.exists():
                print("Skipping existing:", target)
                continue
            print(f"=== {args.dataset} | {method} | seed={seed} ===", flush=True)
            run_training(datasets, args.dataset, method, seed, args.out_dir)


if __name__ == "__main__":
    main()

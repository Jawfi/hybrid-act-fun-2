"""Run the implementation checks (derivatives, bounds, sigmoid recovery, models, minibatch order).

Usage:
    python scripts/check_implementation.py            # activation and model checks only (no data)
    python scripts/check_implementation.py --with-data --data-dir data --split-dir results/splits
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hybrid_activation.checks import (
    check_benchmark_models,
    check_hybrid_activation,
    check_minibatch_order,
    check_recursive_baseline,
)
from hybrid_activation.config import CONFIG


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-data", action="store_true", help="also check minibatch order (downloads MNIST)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--split-dir", default="results/splits")
    args = parser.parse_args()

    check_hybrid_activation()
    check_recursive_baseline()
    check_benchmark_models()

    if args.with_data:
        from hybrid_activation.data import prepare_datasets

        datasets = prepare_datasets(args.data_dir, args.split_dir, names=["MNIST"])
        check_minibatch_order(datasets)

    print("All checks passed.")


if __name__ == "__main__":
    main()

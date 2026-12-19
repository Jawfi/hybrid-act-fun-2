"""Compare the first N epochs of two history.csv files (e.g. a saved run and a re-run).

Usage:
    python scripts/compare_history.py saved/history.csv rerun/history.csv --epochs 3 --tol 1e-6
"""

import argparse
import csv
import sys

COLUMNS = ["train_loss", "train_accuracy_percent", "validation_loss", "validation_accuracy_percent"]


def read(path, n):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))[:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("saved")
    parser.add_argument("rerun")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--tol", type=float, default=1e-6)
    args = parser.parse_args()

    a, b = read(args.saved, args.epochs), read(args.rerun, args.epochs)
    n = min(len(a), len(b))
    worst = 0.0

    for i in range(n):
        for col in COLUMNS:
            diff = abs(float(a[i][col]) - float(b[i][col]))
            worst = max(worst, diff)
            print(f"epoch {i + 1:02d} {col:30s} saved={float(a[i][col]):.8f} rerun={float(b[i][col]):.8f} diff={diff:.2e}")

    print(f"\nmax absolute difference over {n} epochs: {worst:.3e} (tolerance {args.tol:g})")
    sys.exit(0 if worst <= args.tol else 1)


if __name__ == "__main__":
    main()

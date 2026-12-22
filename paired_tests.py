"""Paired comparisons across training seeds, from the saved run outputs.
Usage (from the repository root): python scripts/paired_tests.py
Requires: numpy, pandas, scipy
"""
import glob
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

root = sys.argv[1] if len(sys.argv) > 1 else "results"

test = pd.read_csv(glob.glob(f"{root}/test_evaluation/*/mnist_test_results.csv")[0])
test = test.rename(columns={"test_loss": "loss", "test_accuracy_percent": "acc"})

rows = []
for path in glob.glob(f"{root}/experiment_runs/*/history.csv"):
    method, seed = re.search(r"MNIST_(.*)_seed(\d)", path).groups()
    h = pd.read_csv(path)
    best = h.loc[h.validation_loss.idxmin()]  # earliest epoch on ties
    rows.append((method, int(seed), best.validation_loss, best.validation_accuracy_percent))
val = pd.DataFrame(rows, columns=["method", "seed", "loss", "acc"])


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out


def compare(df, tests):
    res = []
    for metric, a, b in tests:
        w = df.pivot(index="seed", columns="method", values=metric)
        d = (w[a] - w[b]).to_numpy()
        lo, hi = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
        res.append((metric, a, b, d.mean(), lo, hi, stats.ttest_1samp(d, 0).pvalue,
                    int((d > 0).sum()), int((d < 0).sum())))
    out = pd.DataFrame(res, columns="metric a b mean lo hi p n_pos n_neg".split())
    out["p_holm"] = holm(out.p)
    return out


H, B = ["hybrid_learnable", "hybrid_fixed"], ["sigmoid", "tanh", "relu", "silu"]
S = [("hybrid_learnable", "single_learnable"), ("hybrid_fixed", "single_fixed")]
for title, df, tests in [
    ("Test accuracy (percentage points)", test, [("acc", h, b) for h in H for b in B]),
    ("Test cross-entropy", test, [("loss", h, b) for h in H for b in B]),
    ("Validation ablation", val, [(m, a, b) for m in ("loss", "acc") for a, b in S]),
]:
    print(f"\n{title}\n{compare(df, tests).round(5).to_string(index=False)}")

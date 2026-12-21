"""
Paired Wilcoxon signed rank tests between methods.

Runs are paired by (fold, seed), so 6 folds x 3 seeds = 18 pairs.
Note: the 18 runs share 6 folds, so they are not fully independent.
Treat the p values as approximate.

Usage (from the repo root, after train_fl.py for both partitions):
    python scripts/stats_tests.py

Output: results/stats_tests.csv

Author: Hiyumi
"""

from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

RESULTS = Path("results")
METRICS = ["auc_mmas", "bal_acc", "healthy_recall", "damaged_recall"]
PAIRS = [("fedavg", "local"), ("fedavg", "central"), ("fedprox", "fedavg")]


def main():
    rows = []
    for partition in ["condition", "bearing"]:
        path = RESULTS / f"fl_runs_{partition}_env.csv"
        if not path.exists():
            print(f"Missing {path}, skipped")
            continue
        runs = pd.read_csv(path)
        for a, b in PAIRS:
            x = runs[runs.method == a].sort_values(["fold", "seed"]).reset_index(drop=True)
            y = runs[runs.method == b].sort_values(["fold", "seed"]).reset_index(drop=True)
            if x.empty or y.empty:
                continue
            for m in METRICS:
                diff = x[m] - y[m]
                p = wilcoxon(x[m], y[m]).pvalue if (diff != 0).any() else 1.0
                rows.append({"partition": partition, "a": a, "b": b, "metric": m,
                             "mean_a": x[m].mean(), "mean_b": y[m].mean(),
                             "mean_diff": diff.mean(), "a_wins": int((diff > 0).sum()),
                             "n": len(diff), "p_value": p})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "stats_tests.csv", index=False)
    pd.set_option("display.width", 140)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

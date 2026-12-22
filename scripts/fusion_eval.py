"""
Level 3: sensor fusion of vibration (envelope) and motor current features.

Section 7.3 showed that putting current features into the same autoencoder (early fusion)
made results worse. Here we compare that with late fusion: one autoencoder per sensor,
each MMAS divided by its own warning level, then the two are combined.

Methods (same 6 folds as train_central.py, healthy bearings only for training):
  env         envelope features only (the deployed model)
  cur         current features only
  early       env + cur in one autoencoder
  late_max    max(env ratio, cur ratio):  alarm if either sensor is above its level
  late_mean   mean of the two ratios
For every method, warning = max of its value on the healthy train + val bearings, as in 7.4.

  python scripts/fusion_eval.py                 (25 epochs, seeds 0 1 2)
Output: results/fusion_runs.csv (one row per fold, seed and method)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_central import (FEATURES, HEALTHY, N_MMAS, make_fold, normalize_per_client,  # noqa: E402
                           train_ae, recon_error)

OUT = Path("results/fusion_runs.csv")


def mmas(fdf, score):
    s = pd.Series(score, index=fdf.index)
    order = fdf.sort_values(["bearing", "condition", "rep", "window"]).index
    keys = [fdf.loc[order, "bearing"], fdf.loc[order, "condition"]]
    m = s.loc[order].groupby(keys).transform(lambda v: v.rolling(N_MMAS, min_periods=1).mean())
    return m.reindex(fdf.index).to_numpy()


def run(df, sets, k, seed, epochs):
    fdf, test_h, val_h, _ = make_fold(df, k)
    tr = (fdf.split == "train").to_numpy()
    ref = fdf.split.isin(["train", "val"]).to_numpy()
    te = (fdf.split == "test").to_numpy()
    vals = {}
    for name, cols in sets.items():
        x = normalize_per_client(fdf, cols)
        vals[name] = mmas(fdf, recon_error(train_ae(x[tr], epochs, seed), x))
    ratio = {n: vals[n] / vals[n][ref].max() for n in ("env", "cur")}
    vals["late_max"] = np.maximum(ratio["env"], ratio["cur"])
    vals["late_mean"] = (ratio["env"] + ratio["cur"]) / 2

    y = fdf.label.to_numpy()[te]
    rows = []
    for name, v in vals.items():
        warn = v[ref].max()
        pred = (v[te] >= warn).astype(int)
        rows.append({"fold": k + 1, "seed": seed, "method": name, "test_healthy": test_h,
                     "auc_mmas": roc_auc_score(y, v[te]), "bal_acc": balanced_accuracy_score(y, pred),
                     "healthy_recall": float((pred[y == 0] == 0).mean()),
                     "damaged_recall": float((pred[y == 1] == 1).mean())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--features-csv", default=str(FEATURES))
    a = ap.parse_args()

    df = pd.read_csv(a.features_csv)
    env = [c for c in df.columns if c.startswith("env_")]
    cur = [c for c in df.columns if c.startswith(("cur1_", "cur2_"))]
    if not env or not cur:
        raise SystemExit(f"need env_ and cur1_/cur2_ columns in {a.features_csv} (found {len(env)} env, {len(cur)} cur)")
    sets = {"env": env, "cur": cur, "early": env + cur}
    print(f"{len(df)} windows: {len(env)} env features, {len(cur)} current features, "
          f"{a.epochs} epochs, seeds {a.seeds}\n")

    rows = []
    for k in range(len(HEALTHY)):
        for seed in a.seeds:
            r = run(df, sets, k, seed, a.epochs)
            rows += r
            print(f"fold {k + 1} seed {seed}: " + "  ".join(f"{x['method']} AUC {x['auc_mmas']:.3f}" for x in r),
                  flush=True)
    res = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)

    order = ["env", "cur", "early", "late_max", "late_mean"]
    summ = res.groupby("method")[["auc_mmas", "bal_acc", "healthy_recall", "damaged_recall"]].agg(["mean", "std"])
    print("\n=== mean +/- std over folds and seeds ===")
    print(summ.loc[order].round(3).to_string())

    from scipy.stats import wilcoxon
    base = res[res.method == "env"].sort_values(["fold", "seed"])
    print("\nWilcoxon against env (paired by fold and seed):")
    for m in ["early", "late_max", "late_mean"]:
        o = res[res.method == m].sort_values(["fold", "seed"])
        ps = []
        for metric in ["auc_mmas", "bal_acc"]:
            d = o[metric].to_numpy() - base[metric].to_numpy()
            ps.append(f"{metric} diff {d.mean():+.3f} p {wilcoxon(d).pvalue if np.any(d) else 1.0:.3f}")
        print(f"  {m:10s} " + "   ".join(ps))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

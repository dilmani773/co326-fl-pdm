"""
Level 3: offline test of adaptive (per machine) alarm levels.

Idea. One global warning level (max healthy MMAS of the training bearings) gives false alarms
on a healthy machine that simply runs a bit "louder" than the training machines. After
maintenance, the gateway can learn that machine's own healthy level (DCMD "Learn Baseline").

Test, per fold and seed (same folds and model as train_central.py, env features):
  1. Train the central autoencoder, global warning = max MMAS of train + val bearings.
  2. The test healthy bearing plays a machine just after maintenance:
     its first --baseline windows (per condition) are the baseline.
     learned warning = --factor x max MMAS of the baseline.
  3. False alarms: on the remaining windows of that healthy bearing.
  4. Detection: the same machine later runs with a damaged bearing, so every damaged bearing
     is scored with the levels learned on that healthy bearing (same condition).
  Policies:
     global    the normal global level
     learned   the learned level only (can be lower or higher than global)
     raise     max(global, learned): the level can only go up, so it only removes false alarms

  python scripts/adaptive_alarm_eval.py                     (25 epochs, seeds 0 1 2)
  python scripts/adaptive_alarm_eval.py --factor 1.2 --baseline 50
Output: results/adaptive_alarm.csv (one row per fold, seed and policy)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_central import (FEATURES, HEALTHY, feature_columns, make_fold,  # noqa: E402
                           normalize_per_client, train_ae, recon_error, add_mmas)

OUT = Path("results/adaptive_alarm.csv")


def run(df, cols, k, seed, a):
    fdf, test_h, val_h, _ = make_fold(df, k)
    x = normalize_per_client(fdf, cols)
    model = train_ae(x[(fdf.split == "train").to_numpy()], a.epochs, seed)
    fdf["score"] = recon_error(model, x)
    fdf = add_mmas(fdf)   # sorted by bearing, condition, rep, window = time order
    g_warn = fdf[fdf.split.isin(["train", "val"])].mmas.max()

    rows = []
    hb = fdf[fdf.bearing == test_h]
    dmg = fdf[(fdf.split == "test") & (fdf.label == 1)]
    for cond, h in hb.groupby("condition", sort=False):
        base, after = h.iloc[:a.baseline], h.iloc[a.baseline:]
        if after.empty:
            raise SystemExit(f"--baseline {a.baseline} leaves no healthy windows for {test_h} {cond}")
        learned = a.factor * base.mmas.max()
        d = dmg[dmg.condition == cond]
        for pol, w in (("global", g_warn), ("learned", learned), ("raise", max(g_warn, learned))):
            rows.append({"fold": k + 1, "seed": seed, "condition": cond, "policy": pol,
                         "healthy_bearing": test_h, "warning": w, "global_warning": g_warn,
                         "healthy_windows": len(after), "false_alarms": int((after.mmas >= w).sum()),
                         "damaged_windows": len(d), "detected": int((d.mmas >= w).sum())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--features", default="env")
    ap.add_argument("--baseline", type=int, default=50, help="healthy windows per condition to learn from")
    ap.add_argument("--factor", type=float, default=1.2, help="learned warning = factor x max baseline MMAS")
    a = ap.parse_args()

    df = pd.read_csv(FEATURES)
    cols = feature_columns(df, a.features)
    rows = []
    for k in range(len(HEALTHY)):
        for seed in a.seeds:
            r = run(df, cols, k, seed, a)
            rows += r
            s = pd.DataFrame(r).groupby("policy")[["false_alarms", "healthy_windows", "detected",
                                                    "damaged_windows"]].sum()
            print(f"fold {k + 1} seed {seed}: " + "  ".join(
                f"{p} FA {s.loc[p, 'false_alarms'] / s.loc[p, 'healthy_windows']:.3f} "
                f"det {s.loc[p, 'detected'] / s.loc[p, 'damaged_windows']:.3f}" for p in ("global", "learned", "raise")),
                flush=True)
    res = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)

    # rates per fold and seed first, then mean and std over them (like the other tables)
    per = res.groupby(["fold", "seed", "policy"])[["false_alarms", "healthy_windows", "detected",
                                                     "damaged_windows"]].sum()
    per["false_alarm_rate"] = per.false_alarms / per.healthy_windows
    per["healthy_recall"] = 1 - per.false_alarm_rate
    per["damaged_recall"] = per.detected / per.damaged_windows
    per["bal_acc"] = (per.healthy_recall + per.damaged_recall) / 2
    summ = per.groupby("policy")[["healthy_recall", "damaged_recall", "bal_acc"]].agg(["mean", "std"])
    print(f"\nbaseline {a.baseline} windows, factor {a.factor}, {a.epochs} epochs, seeds {a.seeds}")
    print(summ.round(3).to_string())
    print("\nHealthy recall per test healthy bearing (mean over seeds and conditions):")
    hb = per.reset_index()
    hb["bearing"] = hb.fold.map(lambda f: HEALTHY[f - 1])
    print(hb.pivot_table(index="bearing", columns="policy", values="healthy_recall").round(3).to_string())
    lw = res[res.policy == "learned"]
    print(f"\nLearned warning / global warning: mean {(lw.warning / lw.global_warning).mean():.2f}, "
          f"min {(lw.warning / lw.global_warning).min():.2f}, max {(lw.warning / lw.global_warning).max():.2f}")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

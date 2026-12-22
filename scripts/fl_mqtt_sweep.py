"""
Run FL over MQTT for many folds, seeds and dropout rates, and collect the results
(Evaluation goal 4, and the check against the offline train_attack.py runs).

Mosquitto must be running. Each run calls fl_launch.py (server + 5 site processes).
Runs that already have results are skipped, so you can stop with Ctrl+C and run again.

  python scripts/fl_mqtt_sweep.py
  python scripts/fl_mqtt_sweep.py --folds 1 2 --seeds 0 --drops 0 0.3

Output: results/fl_mqtt_sweep.csv (one row per run) and a summary on screen.
"""
import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = Path("results/fl_mqtt_sweep.csv")


def tag(fold, seed, agg, rule, drop):
    return f"fold{fold}_seed{seed}_{agg}_{rule}" + (f"_drop{drop:g}" if drop else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--drops", type=float, nargs="+", default=[0.0, 0.3])
    ap.add_argument("--agg", default="median")
    ap.add_argument("--alarm-rule", default="trim")
    ap.add_argument("--round-timeout", type=float, default=5)
    ap.add_argument("--rerun", action="store_true", help="run again even if results exist")
    a = ap.parse_args()

    runs = [(f, s, d) for d in a.drops for f in a.folds for s in a.seeds]
    print(f"{len(runs)} runs: folds {a.folds}, seeds {a.seeds}, drop rates {a.drops}, {a.agg}/{a.alarm_rule}\n")
    rows = []
    t_all = time.time()
    for i, (f, s, d) in enumerate(runs, 1):
        t = tag(f, s, a.agg, a.alarm_rule, d)
        logdir = Path("results/fl_mqtt") / t
        if a.rerun or not (logdir / "eval_excl.json").exists():
            print(f"[{i}/{len(runs)}] {t} ...", flush=True)
            t0 = time.time()
            r = subprocess.run([sys.executable, "-u", str(HERE / "fl_launch.py"), "--fold", str(f), "--seed", str(s),
                                "--agg", a.agg, "--alarm-rule", a.alarm_rule, "--drop-rate", str(d),
                                "--round-timeout", str(a.round_timeout)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
            if r.returncode != 0 or not (logdir / "eval_excl.json").exists():
                print(f"    failed, see {logdir}", flush=True)
                continue
            print(f"    done in {time.time() - t0:.0f} s", flush=True)
        else:
            print(f"[{i}/{len(runs)}] {t} (already done)", flush=True)

        full = json.loads((logdir / "eval.json").read_text())
        excl = json.loads((logdir / "eval_excl.json").read_text())
        model = json.loads((Path("models") / f"fl_{t}.json").read_text())
        rounds = pd.read_csv(logdir / "rounds.csv")
        row = {"fold": f, "seed": s, "drop": d, "agg": a.agg, "rule": a.alarm_rule,
               "rounds_updated": int((rounds.updates >= 2).sum()),
               "updates_total": int(rounds.updates.sum()),
               "traffic_mb": round((model["fl"]["bytes_down"] + model["fl"]["bytes_up"]) / 1024 / 1024, 4),
               "warning": model["warning_thr"]}
        row.update({k: full[k] for k in ("auc_mmas", "bal_acc", "healthy_recall", "damaged_recall")})
        row.update({f"{k}_excl": excl[k] for k in ("auc_mmas", "bal_acc", "healthy_recall", "damaged_recall")})
        rows.append(row)
        OUT.parent.mkdir(exist_ok=True)
        with OUT.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    print(f"\nAll runs finished in {(time.time() - t_all) / 60:.1f} min. Results: {OUT}\n")
    df = pd.DataFrame(rows)
    m = ["auc_mmas", "bal_acc", "healthy_recall", "damaged_recall", "traffic_mb", "updates_total"]
    print("=== FL over MQTT, mean +/- std over folds and seeds (full test set) ===")
    print(df.groupby("drop")[m].agg(["mean", "std"]).round(3).T.to_string())

    off = Path("results/attack_runs.csv")
    if off.exists():
        o = pd.read_csv(off)
        o = o[(o.aggregator == a.agg) & (o.attack == "none") & (o.rule == a.alarm_rule)]
        j = df[df["drop"] == 0].merge(o, on=["fold", "seed"], suffixes=("", "_off"))
        if len(j):
            print(f"\n=== Check against offline train_attack.py ({a.agg}, {a.alarm_rule}, no attack, "
                  f"same test set, {len(j)} runs) ===")
            for k in ("auc_mmas", "healthy_recall", "damaged_recall"):
                print(f"{k:15s} MQTT {j[k + '_excl'].mean():.3f}   offline {j[k + '_off'].mean():.3f}   "
                      f"mean abs diff {(j[k + '_excl'] - j[k + '_off']).abs().mean():.3f}")


if __name__ == "__main__":
    main()

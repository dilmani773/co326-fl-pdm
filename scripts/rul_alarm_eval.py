"""
Level 3: how good are the RUL alarms that the gateway raises on engines?

Replays every cycle of every C MAPSS test engine through the same edge code the gateway runs
(edge_rul.py: numpy CNN, last 30 cycles, padding at the start). The true RUL of every cycle is
known: true RUL at the last cycle + (last cycle - this cycle), capped at 125 like training.

Per cycle: alarm when predicted RUL <= warning level (default 50).
  recall          share of cycles with true RUL <= warning that have the alarm
  false alarms    share of cycles with true RUL > warning + margin that have the alarm
                  (margin 25 cycles: an alarm a little early is not counted as false)
  missed urgent   cycles with true RUL <= abnormal level (20) and no alarm at all

  python scripts/rul_alarm_eval.py --model models/rul_deploy.json
Output: results/rul_alarm.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edge_rul import EdgeRUL, RULTracker, SENSORS, RUL_CAP  # noqa: E402

OUT = Path("results/rul_alarm.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/rul_deploy.json")
    ap.add_argument("--margin", type=float, default=25)
    a = ap.parse_args()
    m = EdgeRUL(a.model)
    df = pd.read_csv("data/processed/cmapss_test.csv")
    rows = []
    for (fd, unit), e in df.groupby(["fd", "unit"], sort=False):
        e = e.sort_values("cycle")
        end = e.true_rul.dropna().iloc[0]
        tr = RULTracker(m)
        X = e[SENSORS].to_numpy(np.float32)
        for x, cyc, cond in zip(X, e.cycle.to_numpy(), e.cond.to_numpy()):
            pred = tr.update(unit, x, cond)
            rows.append((fd, unit, cyc, pred, min(end + e.cycle.max() - cyc, RUL_CAP)))
    r = pd.DataFrame(rows, columns=["fd", "unit", "cycle", "pred", "true"])
    r["alarm"] = r.pred <= m.warning
    out = []
    for fd, g in list(r.groupby("fd")) + [("all", r)]:
        pos, neg, urg = g.true <= m.warning, g.true > m.warning + a.margin, g.true <= m.abnormal
        out.append({"fd": fd, "cycles": len(g), "cycles_true_le_warning": int(pos.sum()),
                    "recall": g.alarm[pos].mean(), "false_alarm_rate": g.alarm[neg].mean(),
                    "precision": (g.alarm & (g.true <= m.warning + a.margin)).sum() / max(g.alarm.sum(), 1),
                    "missed_urgent": int((urg & ~g.alarm).sum()), "urgent_cycles": int(urg.sum()),
                    "rmse_all_cycles": float(np.sqrt(((g.pred - g.true) ** 2).mean()))})
    res = pd.DataFrame(out)
    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"model {m.name}: alarm when predicted RUL <= {m.warning:g}, margin {a.margin:g}")
    print(res.round(3).to_string(index=False))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

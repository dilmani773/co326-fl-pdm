"""
Prepare NASA C MAPSS for RUL (Level 3).

Reads train_FD00x.txt, test_FD00x.txt and RUL_FD00x.txt (searched for under data/raw/cmapss)
and writes:
  data/processed/cmapss_train.csv   every training cycle, with fd, cond and rul (capped at 125)
  data/processed/cmapss_test.csv    every test cycle, with fd, cond and true_rul at the last cycle

  python scripts/prepare_cmapss.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rul_common import RUL_CAP, condition_of  # noqa: E402

RAW = Path("data/raw/cmapss")
OUT = Path("data/processed")
COLS = ["unit", "cycle", "s1", "s2", "s3"] + [f"x{i}" for i in range(1, 22)]


def find(name):
    hits = list(RAW.rglob(name))
    if not hits:
        sys.exit(f"{name} not found under {RAW}. Extract CMAPSSData.zip there.")
    return hits[0]


def main():
    trains, tests = [], []
    for fd in ["FD001", "FD002", "FD003", "FD004"]:
        tr = pd.read_csv(find(f"train_{fd}.txt"), sep=r"\s+", header=None, names=COLS)
        te = pd.read_csv(find(f"test_{fd}.txt"), sep=r"\s+", header=None, names=COLS)
        rul = pd.read_csv(find(f"RUL_{fd}.txt"), sep=r"\s+", header=None, names=["true_rul"])
        for d in (tr, te):
            d.insert(0, "fd", fd)
            d["cond"] = condition_of(d)
        life = tr.groupby("unit").cycle.transform("max")
        tr["rul"] = (life - tr.cycle).clip(upper=RUL_CAP)
        rul["unit"] = range(1, len(rul) + 1)
        last = te.groupby("unit").cycle.transform("max") == te.cycle
        te = te.merge(rul, on="unit", how="left")
        te.loc[~last.to_numpy(), "true_rul"] = float("nan")
        trains.append(tr)
        tests.append(te)
        print(f"{fd}: {tr.unit.nunique()} train engines, {te.unit.nunique()} test engines, "
              f"conditions {sorted(tr.cond.unique())}")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(trains).to_csv(OUT / "cmapss_train.csv", index=False)
    pd.concat(tests).to_csv(OUT / "cmapss_test.csv", index=False)
    print(f"Wrote {OUT / 'cmapss_train.csv'} and {OUT / 'cmapss_test.csv'}")


if __name__ == "__main__":
    main()

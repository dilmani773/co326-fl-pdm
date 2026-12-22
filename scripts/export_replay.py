"""
Export real Paderborn windows for the machine simulator (replay mode).

Reads the 4 kHz data from prepare_paderborn.py and saves the 1 s windows
of one bearing and one operating condition to a small .npz file.

Usage (from the repo root):
    python scripts/export_replay.py --list
    python scripts/export_replay.py --bearing K001 --condition N15_M07_F10
    python scripts/export_replay.py --bearing KA04 --condition N15_M07_F10 --max-windows 120

Then:
    python scripts/machine_sim.py --machine M1 --replay data/replay/K001_N15_M07_F10.npz
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

IN_DIR = Path("data/processed/paderborn_4k")
OUT_DIR = Path("data/replay")
WIN = 4000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bearing")
    ap.add_argument("--condition", default="N15_M07_F10")
    ap.add_argument("--rep", type=int, help="one measurement only (default: all, in order)")
    ap.add_argument("--max-windows", type=int, default=120)
    ap.add_argument("--list", action="store_true", help="show bearings and conditions")
    args = ap.parse_args()

    index = pd.read_csv(IN_DIR / "index.csv")
    if args.list or not args.bearing:
        print(index.groupby("bearing")["condition"].unique().apply(sorted).to_string())
        return

    sel = index[(index.bearing == args.bearing) & (index.condition == args.condition)]
    if args.rep is not None:
        sel = sel[sel.rep == args.rep]
    if sel.empty:
        raise SystemExit(f"No data for {args.bearing} {args.condition}. Try --list.")

    windows = []
    for r in sel.sort_values("rep").itertuples(index=False):
        vib = np.load(IN_DIR / r.file)["vib"].astype(np.float32)
        n = len(vib) // WIN
        windows.extend(vib[:n * WIN].reshape(n, WIN))
        if len(windows) >= args.max_windows:
            break
    windows = np.stack(windows[:args.max_windows])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.bearing}_{args.condition}.npz"
    np.savez_compressed(out, vib=windows, bearing=args.bearing, condition=args.condition, fs=WIN)
    print(f"Saved {len(windows)} windows of {args.bearing} {args.condition} to {out} "
          f"({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

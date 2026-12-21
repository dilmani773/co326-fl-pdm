"""
Prepare the Paderborn bearing dataset for the CO326 FL project.

What it does
1. Reads every .mat file under data/raw/paderborn/<BEARING>/
2. Keeps vibration_1, phase_current_1, phase_current_2 and bearing temperature
3. Downsamples vibration and current from 64 kHz to 4 kHz (matches the ADXL355)
4. Saves one small .npz per measurement in data/processed/paderborn_4k/
5. Writes data/processed/paderborn_4k/index.csv with labels and operating condition

Usage (from the repo root, in PowerShell):
    python scripts/prepare_paderborn.py --inspect      # look inside one file first
    python scripts/prepare_paderborn.py                # process everything

Author: Hiyumi
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

RAW_DIR = Path("data/raw/paderborn")
OUT_DIR = Path("data/processed/paderborn_4k")

SOURCE_FS = 64_000   # vibration and current sampling rate in the dataset (Hz)
TARGET_FS = 4_000    # ADXL355 maximum output data rate (Hz)

# Operating conditions -> FL client id (natural non IID split)
CONDITIONS = {
    "N15_M07_F10": 0,  # 1500 rpm, 0.7 Nm, 1000 N
    "N09_M07_F10": 1,  # 900 rpm,  0.7 Nm, 1000 N
    "N15_M01_F10": 2,  # 1500 rpm, 0.1 Nm, 1000 N
    "N15_M07_F04": 3,  # 1500 rpm, 0.7 Nm, 400 N
}

HEALTHY = {"K001", "K002", "K003", "K004", "K005", "K006"}
ARTIFICIAL = {"KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09",
              "KI01", "KI03", "KI05", "KI07", "KI08"}
REAL = {"KA04", "KA15", "KA16", "KA22", "KA30", "KB23", "KB24", "KB27",
        "KI04", "KI14", "KI16", "KI17", "KI18", "KI21"}


def damage_type(bearing: str) -> str:
    if bearing in HEALTHY:
        return "healthy"
    if bearing in ARTIFICIAL:
        return "artificial"
    if bearing in REAL:
        return "real"
    return "unknown"


def damage_location(bearing: str) -> str:
    if bearing.startswith("K0"):
        return "none"
    if bearing.startswith("KA"):
        return "outer"
    if bearing.startswith("KI"):
        return "inner"
    if bearing.startswith("KB"):
        return "outer_and_inner"
    return "unknown"


def load_signals(path: Path) -> dict:
    """Return {signal_name: 1D array} for all channels in one .mat file."""
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    keys = [k for k in mat if not k.startswith("__")]
    if len(keys) != 1:
        raise ValueError(f"Expected one struct in {path.name}, found {keys}")
    rec = mat[keys[0]]
    signals = {}
    for ch in np.atleast_1d(rec.Y):
        signals[str(ch.Name)] = np.asarray(ch.Data, dtype=np.float64).ravel()
    return signals


def pick(signals: dict, *candidates: str) -> np.ndarray:
    """Find a channel by exact name, then by substring."""
    for c in candidates:
        if c in signals:
            return signals[c]
    for c in candidates:
        for name, data in signals.items():
            if c in name:
                return data
    raise KeyError(f"None of {candidates} found. Channels: {list(signals)}")


def downsample(x: np.ndarray) -> np.ndarray:
    # resample_poly applies an anti aliasing low pass filter before decimation
    return resample_poly(x, up=1, down=SOURCE_FS // TARGET_FS).astype(np.float32)


def parse_name(stem: str):
    # Example: N15_M07_F10_KA01_1  -> condition, bearing, repetition
    parts = stem.split("_")
    condition = "_".join(parts[:3])
    bearing = parts[3]
    rep = int(parts[4])
    return condition, bearing, rep


def inspect_one():
    files = sorted(RAW_DIR.rglob("*.mat"))
    if not files:
        sys.exit(f"No .mat files under {RAW_DIR.resolve()}")
    f = files[0]
    print(f"File: {f}")
    for name, data in load_signals(f).items():
        print(f"  {name:28s} samples={data.size:>8d}  mean={data.mean():.4f}  std={data.std():.4f}")


def process_all():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW_DIR.rglob("*.mat"))
    if not files:
        sys.exit(f"No .mat files under {RAW_DIR.resolve()}")

    rows, failed = [], []
    for i, f in enumerate(files, 1):
        try:
            condition, bearing, rep = parse_name(f.stem)
            if condition not in CONDITIONS:
                continue
            s = load_signals(f)
            vib = downsample(pick(s, "vibration_1"))
            cur1 = downsample(pick(s, "phase_current_1"))
            cur2 = downsample(pick(s, "phase_current_2"))
            temp = float(np.mean(pick(s, "temp_2_bearing_module", "temp")))

            n = min(len(vib), len(cur1), len(cur2))
            out = OUT_DIR / f"{f.stem}.npz"
            np.savez_compressed(out, vib=vib[:n], cur1=cur1[:n], cur2=cur2[:n],
                                temp=np.float32(temp), fs=TARGET_FS)
            rows.append({
                "file": out.name, "bearing": bearing, "condition": condition,
                "client": CONDITIONS[condition], "rep": rep,
                "damage_type": damage_type(bearing),
                "location": damage_location(bearing),
                "label": 0 if bearing in HEALTHY else 1,
                "n_samples": n, "temp_mean": round(temp, 3),
            })
        except Exception as e:  # some files in the public set are known to be broken
            failed.append((f.name, str(e)))
        if i % 50 == 0:
            print(f"{i}/{len(files)} files done")

    with open(OUT_DIR / "index.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} measurements to {OUT_DIR.resolve()}")
    if failed:
        print(f"{len(failed)} files failed:")
        for name, err in failed:
            print(f"  {name}: {err}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true", help="print the channels of one file and stop")
    args = ap.parse_args()
    inspect_one() if args.inspect else process_all()

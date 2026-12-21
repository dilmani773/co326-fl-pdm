"""
Split the Paderborn data by bearing and extract window features.

Split rule (no bearing appears in two splits):
    train : healthy K001, K002, K003, K004   (autoencoder learns normal only)
    val   : healthy K005                     (sets the warning and abnormal thresholds)
    test  : healthy K006 + all damaged bearings

FL clients = the 4 operating conditions (column "client").

Each 4 s measurement is cut into 1 s windows (4000 samples at 4 kHz).
Features per window:
    vibration, current 1, current 2 : rms, std, peak, crest, kurtosis, skewness
                                       + log energy in 8 frequency bands (0 to 2 kHz)
    temperature                     : one value per measurement

Usage (from the repo root):
    python scripts/make_features.py

Output: data/processed/features.csv

Author: Hiyumi
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

IN_DIR = Path("data/processed/paderborn_4k")
OUT_FILE = Path("data/processed/features.csv")

FS = 4_000
WIN = FS            # 1 s windows
N_BANDS = 8         # 8 bands of 250 Hz from 0 to 2 kHz

TRAIN = {"K001", "K002", "K003", "K004"}
VAL = {"K005"}
TEST_HEALTHY = {"K006"}


def split_of(bearing: str) -> str:
    if bearing in TRAIN:
        return "train"
    if bearing in VAL:
        return "val"
    if bearing in TEST_HEALTHY:
        return "test"
    if bearing.startswith("K0"):
        raise ValueError(f"Healthy bearing {bearing} has no split")
    return "test"  # every damaged bearing is test only


def time_features(x: np.ndarray, p: str) -> dict:
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    return {
        f"{p}_rms": rms,
        f"{p}_std": float(np.std(x)),
        f"{p}_peak": peak,
        f"{p}_crest": peak / rms if rms > 0 else 0.0,
        f"{p}_kurt": float(kurtosis(x, fisher=False)),
        f"{p}_skew": float(skew(x)),
    }


def band_features(x: np.ndarray, p: str) -> dict:
    x = x - np.mean(x)
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), d=1 / FS)
    edges = np.linspace(0, FS / 2, N_BANDS + 1)
    out = {}
    for b in range(N_BANDS):
        mask = (freqs >= edges[b]) & (freqs < edges[b + 1])
        out[f"{p}_band{b}"] = float(np.log10(spec[mask].sum() + 1e-12))
    return out


def main():
    index_path = IN_DIR / "index.csv"
    if not index_path.exists():
        sys.exit(f"Missing {index_path}. Run prepare_paderborn.py first.")
    index = pd.read_csv(index_path)

    rows = []
    for i, r in enumerate(index.itertuples(index=False), 1):
        d = np.load(IN_DIR / r.file)
        split = split_of(r.bearing)
        n_win = len(d["vib"]) // WIN
        for w in range(n_win):
            s = slice(w * WIN, (w + 1) * WIN)
            feat = {
                "bearing": r.bearing, "condition": r.condition, "client": r.client,
                "rep": r.rep, "window": w, "split": split,
                "label": r.label, "damage_type": r.damage_type, "location": r.location,
                "temp": float(d["temp"]),
            }
            for name, key in (("vib", "vib"), ("cur1", "cur1"), ("cur2", "cur2")):
                x = d[key][s].astype(np.float64)
                feat.update(time_features(x, name))
                feat.update(band_features(x, name))
            rows.append(feat)
        if i % 200 == 0:
            print(f"{i}/{len(index)} measurements done")

    df = pd.DataFrame(rows)

    # Leakage check: every bearing must belong to exactly one split
    per_bearing = df.groupby("bearing")["split"].nunique()
    assert (per_bearing == 1).all(), f"Bearing in more than one split: {per_bearing[per_bearing > 1]}"
    # Training and validation must contain healthy data only
    assert (df.loc[df.split.isin(["train", "val"]), "label"] == 0).all(), "Damaged data in train or val"

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)

    feat_cols = [c for c in df.columns if c.startswith(("vib_", "cur1_", "cur2_"))] + ["temp"]
    print(f"\nSaved {len(df)} windows, {len(feat_cols)} features to {OUT_FILE.resolve()}")
    print("\nLeakage checks passed: no bearing in two splits, train and val are healthy only.\n")
    print("Windows per split and label:")
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print("\nWindows per client (train split):")
    print(df[df.split == "train"].groupby("client").size())
    print("\nMean vibration kurtosis by group (healthy should be near 3):")
    print(df.groupby(["split", "label"])["vib_kurt"].mean().round(2))


if __name__ == "__main__":
    main()

"""
Add envelope spectrum features to features.csv.

Why: amplitude features (rms, kurtosis, band energy) also measure how
"loud" a bearing is, and healthy bearings differ a lot in loudness.
A bearing fault makes impulses at a fixed rate (BPFO for the outer ring,
BPFI for the inner ring). The envelope spectrum shows those rates as peaks.
Each feature is a peak to floor ratio, so it does not depend on loudness.

Steps per 1 s window of vibration (4 kHz):
  1. Band pass 500 to 1900 Hz (keeps the impulse energy, removes shaft and mains).
  2. Envelope = magnitude of the Hilbert transform.
  3. FFT of the envelope (1 Hz resolution).
  4. For f in {fr, BPFO, BPFI} and harmonics 1 to 3:
        ratio = max amplitude within +/- 3 % of k*f  /  median amplitude 10 to 400 Hz
     Stored as log10(ratio).
  5. Also: kurtosis of the envelope.

Bearing 6203 geometry used for fault frequencies (check against the
Paderborn documentation): 8 balls, ball diameter 6.75 mm, pitch diameter 28.55 mm.

Usage (from the repo root, after make_features.py):
    python scripts/add_envelope_features.py

Author: Hiyumi
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import kurtosis

IN_DIR = Path("data/processed/paderborn_4k")
FEATURES = Path("data/processed/features.csv")

FS = 4_000
WIN = FS
BAND = (500, 1900)
TOL = 0.03

N_BALLS, D_BALL, D_PITCH = 8, 6.75, 28.55
BPFO_FACTOR = N_BALLS / 2 * (1 - D_BALL / D_PITCH)   # about 3.05
BPFI_FACTOR = N_BALLS / 2 * (1 + D_BALL / D_PITCH)   # about 4.95

SOS = butter(4, BAND, btype="bandpass", fs=FS, output="sos")


def rpm_of(condition: str) -> float:
    # "N15_M07_F10" -> 1500 rpm, "N09_..." -> 900 rpm
    return int(condition[1:3]) * 100.0


def envelope_features(x: np.ndarray, rpm: float) -> dict:
    x = x - x.mean()
    env = np.abs(hilbert(sosfiltfilt(SOS, x)))
    env = env - env.mean()
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    freqs = np.fft.rfftfreq(len(env), d=1 / FS)
    floor = np.median(spec[(freqs >= 10) & (freqs <= 400)]) + 1e-12

    fr = rpm / 60.0
    out = {"env_kurt": float(kurtosis(np.abs(hilbert(sosfiltfilt(SOS, x))), fisher=False))}
    for name, f in (("fr", fr), ("bpfo", BPFO_FACTOR * fr), ("bpfi", BPFI_FACTOR * fr)):
        for k in (1, 2, 3):
            fk = k * f
            m = (freqs >= fk * (1 - TOL)) & (freqs <= fk * (1 + TOL))
            out[f"env_{name}_h{k}"] = float(np.log10(spec[m].max() / floor))
    return out


def main():
    df = pd.read_csv(FEATURES)
    df = df.drop(columns=[c for c in df.columns if c.startswith("env_")])
    index = pd.read_csv(IN_DIR / "index.csv")

    rows = []
    for i, r in enumerate(index.itertuples(index=False), 1):
        vib = np.load(IN_DIR / r.file)["vib"].astype(np.float64)
        rpm = rpm_of(r.condition)
        for w in range(len(vib) // WIN):
            feat = {"bearing": r.bearing, "condition": r.condition, "rep": r.rep, "window": w}
            feat.update(envelope_features(vib[w * WIN:(w + 1) * WIN], rpm))
            rows.append(feat)
        if i % 200 == 0:
            print(f"{i}/{len(index)} measurements done")

    env = pd.DataFrame(rows)
    keys = ["bearing", "condition", "rep", "window"]
    merged = df.merge(env, on=keys, how="left", validate="one_to_one")
    assert merged.filter(like="env_").notna().all().all(), "Some windows have no envelope features"
    merged.to_csv(FEATURES, index=False)

    env_cols = [c for c in merged.columns if c.startswith("env_")]
    print(f"\nAdded {len(env_cols)} envelope features to {FEATURES.resolve()}")
    print(f"BPFO = {BPFO_FACTOR:.3f} x shaft speed, BPFI = {BPFI_FACTOR:.3f} x shaft speed\n")
    print("Median envelope peak ratio (log10) by damage location:")
    print(merged.groupby("location")[["env_bpfo_h1", "env_bpfi_h1", "env_kurt"]].median().round(2))


if __name__ == "__main__":
    main()

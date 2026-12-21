"""
Phase 3: central autoencoder baseline with leave one bearing out folds.

Folds (6): fold k uses healthy bearing H[k] as test, H[k+1] as val,
the other 4 healthy bearings as train. All 14 damaged bearings are test in every fold.

Steps per fold and seed:
  1. Normalize each client (operating condition) with the mean and std of
     its own train rows only.
  2. Train an autoencoder on train rows (healthy only).
  3. Score = reconstruction error per window.
     MMAS = moving average of the score over the last N_MMAS windows
     of the same bearing and condition.
  4. Thresholds from healthy train + val rows:
        warning  = max MMAS
        abnormal = 1.5 x warning
  5. Test metrics: AUC (raw score and MMAS), balanced accuracy,
     healthy recall, damaged recall, per bearing detection rate.

Usage (from the repo root):
    python scripts/train_central.py
    python scripts/train_central.py --epochs 20 --seeds 0     (quick test)
    python scripts/train_central.py --features vib            (feature ablation)
    Feature sets: all, no_temp, vib, cur, env, vib_env

Outputs:
    results/central_runs_<set>.csv         one row per fold and seed
    results/central_per_bearing_<set>.csv  detection rate per test bearing

Author: Hiyumi
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

FEATURES = Path("data/processed/features.csv")
OUT_DIR = Path("results")

HEALTHY = ["K001", "K002", "K003", "K004", "K005", "K006"]
N_MMAS = 10
ABNORMAL_FACTOR = 1.5


FEATURE_SETS = {
    "all": (("vib_", "cur1_", "cur2_"), True),
    "no_temp": (("vib_", "cur1_", "cur2_"), False),
    "vib": (("vib_",), False),
    "cur": (("cur1_", "cur2_"), False),
    "env": (("env_",), False),
    "vib_env": (("vib_", "env_"), False),
}


def feature_columns(df, name="all"):
    prefixes, use_temp = FEATURE_SETS[name]
    cols = [c for c in df.columns if c.startswith(prefixes)]
    return cols + (["temp"] if use_temp else [])


def make_fold(df, k):
    test_h = HEALTHY[k]
    val_h = HEALTHY[(k + 1) % len(HEALTHY)]
    train_h = [b for b in HEALTHY if b not in (test_h, val_h)]
    split = np.where(df.bearing.isin(train_h), "train",
             np.where(df.bearing == val_h, "val", "test"))
    out = df.copy()
    out["split"] = split
    # Leakage checks
    assert (out.loc[out.split.isin(["train", "val"]), "label"] == 0).all()
    assert out.groupby("bearing")["split"].nunique().max() == 1
    return out, test_h, val_h, train_h


def normalize_per_client(df, cols):
    x = df[cols].to_numpy(dtype=np.float32).copy()
    for c in df.client.unique():
        rows = (df.client == c).to_numpy()
        train_rows = rows & (df.split == "train").to_numpy()
        mu = x[train_rows].mean(axis=0)
        sd = x[train_rows].std(axis=0) + 1e-6
        x[rows] = (x[rows] - mu) / sd
    return x


class AutoEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 8))
        self.dec = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, d))

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(x_train, epochs, seed, lr=1e-3, batch=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = AutoEncoder(x_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    data = torch.from_numpy(x_train)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(data), generator=gen)
        for i in range(0, len(data), batch):
            xb = data[perm[i:i + batch]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
    return model


def recon_error(model, x):
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(x)
        return ((model(xt) - xt) ** 2).mean(dim=1).numpy()


def add_mmas(df):
    df = df.sort_values(["bearing", "condition", "rep", "window"]).copy()
    df["mmas"] = (df.groupby(["bearing", "condition"])["score"]
                    .transform(lambda s: s.rolling(N_MMAS, min_periods=1).mean()))
    return df


def run(df, cols, k, seed, epochs):
    fdf, test_h, val_h, train_h = make_fold(df, k)
    x = normalize_per_client(fdf, cols)
    tr = (fdf.split == "train").to_numpy()
    model = train_ae(x[tr], epochs, seed)
    fdf["score"] = recon_error(model, x)
    fdf = add_mmas(fdf)

    ref = fdf[fdf.split.isin(["train", "val"])]
    warning = ref.mmas.max()
    abnormal = ABNORMAL_FACTOR * warning

    te = fdf[fdf.split == "test"].copy()
    te["status"] = np.select([te.mmas >= abnormal, te.mmas >= warning], [2, 1], default=0)
    y = te.label.to_numpy()
    pred = (te.status >= 1).astype(int).to_numpy()

    row = {
        "fold": k + 1, "seed": seed, "test_healthy": test_h, "val": val_h,
        "auc_score": roc_auc_score(y, te.score), "auc_mmas": roc_auc_score(y, te.mmas),
        "bal_acc": balanced_accuracy_score(y, pred),
        "healthy_recall": float((pred[y == 0] == 0).mean()),
        "damaged_recall": float((pred[y == 1] == 1).mean()),
        "warning_thr": warning, "abnormal_thr": abnormal,
    }
    per_bearing = (te.groupby("bearing")
                     .agg(label=("label", "first"), damage_type=("damage_type", "first"),
                          detected=("status", lambda s: float((s >= 1).mean())),
                          abnormal=("status", lambda s: float((s == 2).mean())))
                     .reset_index())
    per_bearing["fold"], per_bearing["seed"] = k + 1, seed
    return row, per_bearing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="all")
    args = ap.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    df = pd.read_csv(FEATURES)
    cols = feature_columns(df, args.features)
    print(f"Feature set: {args.features}")
    print(f"{len(df)} windows, {len(cols)} features, {len(HEALTHY)} folds, seeds {args.seeds}\n")

    rows, pbs = [], []
    for k in range(len(HEALTHY)):
        for seed in args.seeds:
            row, pb = run(df, cols, k, seed, args.epochs)
            rows.append(row)
            pbs.append(pb)
            print(f"fold {k + 1} (test {row['test_healthy']}, val {row['val']}) seed {seed}: "
                  f"AUC {row['auc_mmas']:.3f}  bal acc {row['bal_acc']:.3f}  "
                  f"healthy rec {row['healthy_recall']:.3f}  damaged rec {row['damaged_recall']:.3f}")

    runs = pd.DataFrame(rows)
    per_bearing = pd.concat(pbs, ignore_index=True)
    OUT_DIR.mkdir(exist_ok=True)
    runs.to_csv(OUT_DIR / f"central_runs_{args.features}.csv", index=False)
    per_bearing.to_csv(OUT_DIR / f"central_per_bearing_{args.features}.csv", index=False)

    print("\n=== Summary over all folds and seeds (mean +/- std) ===")
    for m in ["auc_score", "auc_mmas", "bal_acc", "healthy_recall", "damaged_recall"]:
        print(f"{m:15s} {runs[m].mean():.3f} +/- {runs[m].std():.3f}")

    print("\n=== Healthy recall per test bearing (false alarms if low) ===")
    print(runs.groupby("test_healthy")["healthy_recall"].mean().round(3))

    print("\n=== Detection rate per damaged bearing (lowest first) ===")
    dmg = per_bearing[per_bearing.label == 1]
    print(dmg.groupby(["bearing", "damage_type"])["detected"].mean().sort_values().round(3))


if __name__ == "__main__":
    main()

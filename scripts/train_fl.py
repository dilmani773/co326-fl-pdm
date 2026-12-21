"""
Phase 4: federated learning versus local and central training.

Same 6 leave one bearing out folds, same autoencoder, same thresholds
and metrics as train_central.py. Clients = the 4 operating conditions.

Methods:
  local   : each client trains its own model on its own data only
            and uses its own thresholds (lower bound)
  central : all train data pooled on one server (upper bound, no privacy)
  fedavg  : FedAvg, weighted by client sample count
  fedprox : FedAvg plus a proximal term mu/2 * ||w - w_global||^2 in local training

Partitions (--partition):
  condition : FL client = operating condition. Every client has all train bearings.
  bearing   : FL client = one train bearing (one machine) with all 4 conditions.
              Val and test bearings are new machines.
  In both cases features are normalized per operating condition. In the bearing
  partition this is done with federated statistics (each client sends sum, sum of
  squares and count per condition), which gives the same numbers as pooled stats.

Same number of gradient steps for every method (central overfits otherwise):
  fedavg, fedprox : ROUNDS x LOCAL_EPOCHS epochs on each client
  local           : ROUNDS x LOCAL_EPOCHS epochs on its own data
  central         : ROUNDS x LOCAL_EPOCHS / n_clients epochs on pooled data

Local in the bearing partition: each site model is tested on all test machines
with its own threshold; the metrics are averaged over the sites.

Thresholds in FL: each client computes its own max MMAS on its healthy
train and val rows and sends only that number. The server takes the max.
No raw data leaves a client.

Usage (from the repo root):
    python scripts/train_fl.py
    python scripts/train_fl.py --rounds 10 --seeds 0          (quick test)
    python scripts/train_fl.py --partition bearing

Outputs:
    results/fl_runs_<partition>_<features>.csv         one row per fold, seed and method
    results/fl_per_bearing_<partition>_<features>.csv  detection rate per test bearing

Author: Hiyumi
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from train_central import (HEALTHY, FEATURE_SETS, ABNORMAL_FACTOR, feature_columns,
                           make_fold, normalize_per_client, AutoEncoder, recon_error, add_mmas)

FEATURES = Path("data/processed/features.csv")
OUT_DIR = Path("results")
LR, BATCH = 1e-3, 64


def local_train(model, x, epochs, gen, mu=0.0, global_params=None):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    data = torch.from_numpy(x)
    for _ in range(epochs):
        perm = torch.randperm(len(data), generator=gen)
        for i in range(0, len(data), BATCH):
            xb = data[perm[i:i + BATCH]]
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            if mu > 0:
                prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
                loss = loss + mu / 2 * prox
            loss.backward()
            opt.step()
    return model


def fed_train(client_data, d, rounds, local_epochs, seed, mu=0.0):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    global_model = AutoEncoder(d)
    n = np.array([len(x) for x in client_data], dtype=np.float64)
    w = n / n.sum()
    for _ in range(rounds):
        global_params = [p.detach().clone() for p in global_model.parameters()]
        states = []
        for x in client_data:
            m = copy.deepcopy(global_model)
            local_train(m, x, local_epochs, gen, mu, global_params)
            states.append(m.state_dict())
        avg = {k: sum(wi * s[k] for wi, s in zip(w, states)) for k in states[0]}
        global_model.load_state_dict(avg)
    return global_model


def evaluate(fdf, thresholds):
    """thresholds: dict client -> warning threshold."""
    ref_warn = fdf.client.map(thresholds)
    te_mask = fdf.split == "test"
    te = fdf[te_mask].copy()
    warn = ref_warn[te_mask].to_numpy()
    te["status"] = np.select([te.mmas >= ABNORMAL_FACTOR * warn, te.mmas >= warn], [2, 1], default=0)
    y = te.label.to_numpy()
    pred = (te.status >= 1).astype(int).to_numpy()
    row = {
        "auc_score": roc_auc_score(y, te.score), "auc_mmas": roc_auc_score(y, te.mmas),
        "bal_acc": balanced_accuracy_score(y, pred),
        "healthy_recall": float((pred[y == 0] == 0).mean()),
        "damaged_recall": float((pred[y == 1] == 1).mean()),
    }
    for c, g in te.groupby("client"):
        row[f"auc_client{c}"] = roc_auc_score(g.label, g.mmas) if g.label.nunique() == 2 else np.nan
    per_bearing = (te.groupby("bearing")
                     .agg(label=("label", "first"),
                          detected=("status", lambda s: float((s >= 1).mean())))
                     .reset_index())
    return row, per_bearing


def assign_fl_clients(fdf, partition):
    tr = fdf.split == "train"
    if partition == "condition":
        fl = np.where(tr, fdf.client, -1)
    else:
        train_b = sorted(fdf.loc[tr, "bearing"].unique())
        ids = fdf.bearing.map({b: i for i, b in enumerate(train_b)})
        fl = np.where(tr, ids.fillna(-1), -1)
    fdf["fl_client"] = fl.astype(int)
    return sorted(set(fdf.fl_client) - {-1})


def train_one(x, epochs, seed):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    return local_train(AutoEncoder(x.shape[1]), x, epochs, gen)


def run_fold(df, cols, k, seed, method, args):
    fdf, test_h, val_h, _ = make_fold(df, k)
    x = normalize_per_client(fdf, cols)
    fl_ids = assign_fl_clients(fdf, args.partition)
    conditions = sorted(fdf.client.unique())
    budget = args.rounds * args.local_epochs

    if method == "local" and args.partition == "condition":
        scores = np.zeros(len(fdf), dtype=np.float32)
        for i, c in enumerate(fl_ids):
            rows = (fdf.client == c).to_numpy()
            m = train_one(x[(fdf.fl_client == c).to_numpy()], budget, seed * 100 + i)
            scores[rows] = recon_error(m, x[rows])
        fdf["score"] = scores
        fdf = add_mmas(fdf)
        ref = fdf[fdf.split.isin(["train", "val"])]
        row, pb = evaluate(fdf, ref.groupby("client")["mmas"].max().to_dict())

    elif method == "local":
        site_rows, site_pbs = [], []
        for i, c in enumerate(fl_ids):
            m = train_one(x[(fdf.fl_client == c).to_numpy()], budget, seed * 100 + i)
            g = fdf.copy()
            g["score"] = recon_error(m, x)
            g = add_mmas(g)
            thr = g.loc[g.fl_client == c, "mmas"].max()
            r, p = evaluate(g, {cl: thr for cl in conditions})
            site_rows.append(r)
            site_pbs.append(p)
        row = pd.DataFrame(site_rows).mean(numeric_only=True).to_dict()
        pb = (pd.concat(site_pbs).groupby("bearing")
                .agg(label=("label", "first"), detected=("detected", "mean")).reset_index())

    else:
        if method == "central":
            epochs = args.central_epochs or max(1, budget // len(fl_ids))
            model = train_one(x[(fdf.split == "train").to_numpy()], epochs, seed)
        else:
            client_data = [x[(fdf.fl_client == c).to_numpy()] for c in fl_ids]
            mu = args.mu if method == "fedprox" else 0.0
            model = fed_train(client_data, x.shape[1], args.rounds, args.local_epochs, seed, mu)
        fdf["score"] = recon_error(model, x)
        fdf = add_mmas(fdf)
        # Each client (and the val site) sends only its max MMAS; the server takes the max
        warning = fdf[fdf.split.isin(["train", "val"])]["mmas"].max()
        row, pb = evaluate(fdf, {c: warning for c in conditions})

    row.update({"method": method, "fold": k + 1, "seed": seed, "test_healthy": test_h, "val": val_h})
    pb["method"], pb["fold"], pb["seed"] = method, k + 1, seed
    return row, pb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=list(FEATURE_SETS), default="env")
    ap.add_argument("--partition", choices=["condition", "bearing"], default="condition")
    ap.add_argument("--central-epochs", type=int, default=0,
                    help="0 = match gradient steps (rounds x local epochs / n clients)")
    ap.add_argument("--methods", nargs="+", default=["local", "central", "fedavg", "fedprox"])
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""

    df = pd.read_csv(FEATURES)
    cols = feature_columns(df, args.features)
    n_params = sum(p.numel() for p in AutoEncoder(len(cols)).parameters())
    print(f"Partition: {args.partition}  Feature set: {args.features} ({len(cols)} features)  "
          f"methods {args.methods}")
    print(f"Model: {n_params} parameters = {n_params * 4 / 1024:.1f} KB per model update (float32)")
    print(f"FL traffic per round: 4 clients x 2 directions x "
          f"{n_params * 4 / 1024:.1f} KB = {4 * 2 * n_params * 4 / 1024:.1f} KB\n")

    rows, pbs = [], []
    for method in args.methods:
        for k in range(len(HEALTHY)):
            for seed in args.seeds:
                row, pb = run_fold(df, cols, k, seed, method, args)
                rows.append(row)
                pbs.append(pb)
                print(f"{method:8s} fold {k + 1} seed {seed}: AUC {row['auc_mmas']:.3f}  "
                      f"bal acc {row['bal_acc']:.3f}  healthy rec {row['healthy_recall']:.3f}  "
                      f"damaged rec {row['damaged_recall']:.3f}")

    runs = pd.DataFrame(rows)
    per_bearing = pd.concat(pbs, ignore_index=True)
    OUT_DIR.mkdir(exist_ok=True)
    runs.to_csv(OUT_DIR / f"fl_runs_{args.partition}_{args.features}{tag}.csv", index=False)
    per_bearing.to_csv(OUT_DIR / f"fl_per_bearing_{args.partition}_{args.features}{tag}.csv", index=False)

    metrics = ["auc_mmas", "bal_acc", "healthy_recall", "damaged_recall"]
    order = [m for m in ["local", "central", "fedavg", "fedprox"] if m in args.methods]
    summary = runs.groupby("method")[metrics].agg(["mean", "std"]).reindex(order)
    print("\n=== Evaluation goal 1: mean +/- std over folds and seeds ===")
    for m in order:
        cells = "  ".join(f"{x} {summary.loc[m, (x, 'mean')]:.3f}+/-{summary.loc[m, (x, 'std')]:.3f}"
                          for x in metrics)
        print(f"{m:8s} {cells}")

    client_cols = [c for c in runs.columns if c.startswith("auc_client")]
    print("\n=== AUC per operating condition ===")
    print(runs.groupby("method")[client_cols].mean().reindex(order).round(3))


if __name__ == "__main__":
    main()

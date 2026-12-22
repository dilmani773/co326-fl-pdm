"""
Level 3: federated remaining useful life (RUL) on NASA C MAPSS.

Each subset is one plant (FL site): FD001, FD002, FD003, FD004. The sites differ a lot:
1 or 6 operating conditions, 1 or 2 fault modes, 100 to 260 engines. So the data is non IID.
Each site is tested on its own official test set (last 30 cycles of each test engine, true RUL).

Methods (same number of gradient steps as in train_fl.py):
  local   : each site trains alone (its own normalization) for ROUNDS x LOCAL_EPOCHS epochs
  central : all training data pooled, ROUNDS x LOCAL_EPOCHS / 4 epochs
  fedavg  : FedAvg weighted by window count, ROUNDS rounds of LOCAL_EPOCHS local epochs
  fedprox : FedAvg plus a proximal term mu
  median  : per weight median of the 4 updates (the robust rule of the anomaly system)
Normalization per operating condition; in FL from site sums (same values as pooled data).

Metrics: RMSE in cycles (lower is better) and the PHM08 score (late predictions cost more).

  python scripts/train_rul_fl.py                       (all methods, 3 seeds)
  python scripts/train_rul_fl.py --rounds 5 --seeds 0  (quick test)

Outputs: results/rul_runs.csv, models/rul_<method>_seed<s>.pt
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rul_common import (RULNet, RUL_CAP, site_stats, merge_stats, normalize, windows,  # noqa: E402
                        predict, rmse, nasa_score)

DATA = Path("data/processed")
OUT = Path("results/rul_runs.csv")
SITES = ["FD001", "FD002", "FD003", "FD004"]
LR, BATCH = 1e-3, 256


def site_data(train, test, norm_for):
    """norm_for(fd) -> normalization dict for that site. Returns per site arrays."""
    data = {}
    for fd in SITES:
        tr, te = train[train.fd == fd], test[test.fd == fd]
        norm = norm_for(fd)
        Xtr, end = windows(tr, normalize(tr, norm))
        ytr = (tr.rul.to_numpy()[end] / RUL_CAP).astype(np.float32)
        Xte, end_te = windows(te, normalize(te, norm), last_only=True)
        yte = te.true_rul.to_numpy()[end_te]
        data[fd] = (Xtr, ytr, Xte, yte)
    return data


def train_local(model, X, y, epochs, gen, mu=0.0, global_params=None):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(Xt[b]), yt[b])
            if mu > 0:
                loss = loss + mu / 2 * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
            loss.backward()
            opt.step()
    return model


def aggregate(states, weights, rule):
    out = {}
    for k in states[0]:
        stack = torch.stack([s[k].float() for s in states])
        if rule == "median":
            out[k] = stack.median(dim=0).values          # same rule as train_attack.py
        else:
            w = torch.tensor(weights, dtype=torch.float32)
            w = (w / w.sum()).view(-1, *[1] * (stack.dim() - 1))
            out[k] = (w * stack).sum(0)
    return out


def evaluate(model, data, fds):
    return {fd: (rmse(predict(model, data[fd][2]), data[fd][3]),
                 nasa_score(predict(model, data[fd][2]), data[fd][3])) for fd in fds}


def run(method, seed, a, train, test, global_norm, local_norms):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    budget = a.rounds * a.local_epochs
    if method == "local":
        data = site_data(train, test, lambda fd: local_norms[fd])
        res = {}
        for i, fd in enumerate(SITES):
            torch.manual_seed(seed * 100 + i)
            m = train_local(RULNet(), data[fd][0], data[fd][1], budget, torch.Generator().manual_seed(seed * 100 + i))
            res.update(evaluate(m, data, [fd]))
        return res, None
    data = site_data(train, test, lambda fd: global_norm)
    if method == "central":
        X = np.concatenate([data[fd][0] for fd in SITES])
        y = np.concatenate([data[fd][1] for fd in SITES])
        model = train_local(RULNet(), X, y, max(1, budget // len(SITES)), gen)
        return evaluate(model, data, SITES), model
    model = RULNet()
    mu = a.mu if method == "fedprox" else 0.0
    rule = "median" if method == "median" else "fedavg"
    weights = [len(data[fd][0]) for fd in SITES]
    for _ in range(a.rounds):
        gparams = [p.detach().clone() for p in model.parameters()]
        states = []
        for fd in SITES:
            m = copy.deepcopy(model)
            train_local(m, data[fd][0], data[fd][1], a.local_epochs, gen, mu, gparams)
            states.append(m.state_dict())
        model.load_state_dict(aggregate(states, weights, rule))
    return evaluate(model, data, SITES), model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["local", "central", "fedavg", "fedprox", "median"])
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    train = pd.read_csv(DATA / "cmapss_train.csv")
    test = pd.read_csv(DATA / "cmapss_test.csv")
    reports = {fd: site_stats(train[train.fd == fd]) for fd in SITES}
    global_norm = merge_stats(list(reports.values()))                 # federated statistics
    local_norms = {fd: merge_stats([reports[fd]]) for fd in SITES}

    n_params = sum(p.numel() for p in RULNet().parameters())
    print(f"Sites {SITES}, model {n_params} parameters ({n_params * 4 / 1024:.1f} KB float32), "
          f"{a.rounds} rounds x {a.local_epochs} local epochs")
    print(f"FL traffic: {a.rounds} rounds x 4 sites x 2 directions x {n_params * 4 / 1024:.1f} KB = "
          f"{a.rounds * 8 * n_params * 4 / 1024 / 1024:.2f} MB\n")

    rows = []
    Path("models").mkdir(exist_ok=True)
    for method in a.methods:
        for seed in a.seeds:
            t0 = time.time()
            res, model = run(method, seed, a, train, test, global_norm, local_norms)
            for fd, (r, s) in res.items():
                rows.append({"method": method, "seed": seed, "fd": fd, "rmse": r, "score": s})
            if model is not None:
                torch.save({"state": model.state_dict(), "norm": {int(k): (v[0].tolist(), v[1].tolist())
                                                                   for k, v in global_norm.items()}},
                           f"models/rul_{method}_seed{seed}.pt")
            print(f"{method:8s} seed {seed}: " + "  ".join(f"{fd} RMSE {r:5.1f}" for fd, (r, _) in res.items())
                  + f"   ({time.time() - t0:.0f} s)", flush=True)
            OUT.parent.mkdir(exist_ok=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)

    df = pd.DataFrame(rows)
    order = [m for m in a.methods]
    print("\n=== RMSE in cycles, mean +/- std over seeds (lower is better) ===")
    t = df.groupby(["method", "fd"]).rmse.agg(["mean", "std"])
    print(f"{'method':8s} " + " ".join(f"{fd:>13s}" for fd in SITES) + f" {'mean':>7s}")
    for m in order:
        cells = " ".join(f"{t.loc[(m, fd), 'mean']:6.1f} +/-{t.loc[(m, fd), 'std'] if not np.isnan(t.loc[(m, fd), 'std']) else 0:4.1f}"
                         for fd in SITES)
        print(f"{m:8s} {cells} {df[df.method == m].rmse.mean():7.1f}")
    print("\n=== PHM08 score, mean over seeds (lower is better) ===")
    s = df.groupby(["method", "fd"]).score.mean().unstack().reindex(order)[SITES]
    print(s.round(0).to_string())
    print(f"\nResults: {OUT}")


if __name__ == "__main__":
    main()

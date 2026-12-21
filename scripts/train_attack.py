"""
Evaluation goal 3: poisoning attacks against FL and robust aggregation.

Setting: bearing partition (each site = one machine), FedAvg schedule of
10 rounds x 10 local epochs, envelope features. One of the 4 sites
(25%) is malicious.

Attacks:
  none       : all sites honest
  data       : the attacker trains on damaged windows as if they were healthy,
               so the model learns that damage is normal. The attacker uses
               3 damaged bearings (POISON) that are removed from the test set
               in EVERY run of this script, so no test data is used for training.
  noise      : the attacker sends random weights (global + N(0, 1))
  signflip   : the attacker sends global - 5 x (its real update)
  threshold  : the attacker trains honestly but reports 100 x its real max MMAS,
               so the alarm level becomes so high that alarms never fire.

Aggregators: fedavg, median (coordinate wise), trimmed mean (drop the highest
and lowest value per coordinate), krum (pick the one update closest to the others).
Note: Krum needs n >= 2f + 3 for its guarantee. With n = 4 and f = 1 we use
n - f - 2 = 1 neighbour, so it runs without the guarantee.

Alarm level rules (the 4 sites and the validation site each report their max MMAS):
  max  : warning = largest report (the rule used so far)
  trim : warning = second largest report (drops the top f = 1 report)

Usage (from the repo root):
    python scripts/train_attack.py
    python scripts/train_attack.py --seeds 0 --folds 1 2        (quick test)

Outputs:
    results/attack_runs.csv   one row per fold, seed, aggregator, attack and rule

Author: Hiyumi
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from train_central import HEALTHY, feature_columns, make_fold, normalize_per_client, AutoEncoder, recon_error, add_mmas
from train_fl import local_train, evaluate, assign_fl_clients

FEATURES = Path("data/processed/features.csv")
OUT_DIR = Path("results")

POISON = ["KA04", "KI16", "KB24"]   # one outer, one inner, one combined damage
ATTACKER = 0                        # index of the malicious site
F = 1                               # number of malicious sites
AGGREGATORS = ["fedavg", "median", "trimmed", "krum"]
TRAIN_ATTACKS = ["none", "data", "noise", "signflip"]


def aggregate(vectors, weights, method):
    V = torch.stack(vectors)
    if method == "fedavg":
        w = torch.tensor(weights, dtype=V.dtype)
        return (w[:, None] * V).sum(0) / w.sum()
    if method == "median":
        return V.median(dim=0).values
    if method == "trimmed":
        s = V.sort(dim=0).values
        return s[F:len(vectors) - F].mean(0)
    if method == "krum":
        n = len(vectors)
        k = max(1, n - F - 2)
        d = torch.cdist(V, V) ** 2
        scores = [d[i][torch.arange(n) != i].sort().values[:k].sum() for i in range(n)]
        return V[int(torch.stack(scores).argmin())]
    raise ValueError(method)


def fed_train_attacked(client_data, poison_x, d, rounds, local_epochs, seed, agg, attack):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    noise_gen = torch.Generator().manual_seed(seed + 999)
    model = AutoEncoder(d)
    for _ in range(rounds):
        g = parameters_to_vector(model.parameters()).detach().clone()
        vecs, weights = [], []
        for i, x in enumerate(client_data):
            data = x
            if i == ATTACKER and attack == "data":
                data = np.concatenate([x, poison_x])
            m = copy.deepcopy(model)
            local_train(m, data, local_epochs, gen)
            v = parameters_to_vector(m.parameters()).detach().clone()
            if i == ATTACKER and attack == "noise":
                v = g + torch.randn(g.shape, generator=noise_gen)
            if i == ATTACKER and attack == "signflip":
                v = g - 5.0 * (v - g)
            vecs.append(v)
            weights.append(float(len(data)))
        vector_to_parameters(aggregate(vecs, weights, agg), model.parameters())
    return model


def site_reports(fdf, fl_ids):
    """Max MMAS that each site reports: the train sites and the validation site."""
    reports = [fdf.loc[fdf.fl_client == c, "mmas"].max() for c in fl_ids]
    reports.append(fdf.loc[fdf.split == "val", "mmas"].max())
    return reports


def warning_level(reports, rule):
    s = sorted(reports, reverse=True)
    return s[0] if rule == "max" else s[F]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=10)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(1, len(HEALTHY) + 1)))
    ap.add_argument("--aggregators", nargs="+", default=AGGREGATORS)
    args = ap.parse_args()

    df = pd.read_csv(FEATURES)
    cols = feature_columns(df, "env")
    print(f"Attacker: site {ATTACKER} of 4. Poison bearings (removed from test): {POISON}")
    print(f"Schedule: {args.rounds} rounds x {args.local_epochs} local epochs\n")

    rows = []
    for k in [f - 1 for f in args.folds]:
        fdf0, test_h, val_h, _ = make_fold(df, k)
        fdf0.loc[fdf0.bearing.isin(POISON), "split"] = "poison"
        x = normalize_per_client(fdf0, cols)
        fl_ids = assign_fl_clients(fdf0, "bearing")
        client_data = [x[(fdf0.fl_client == c).to_numpy()] for c in fl_ids]
        poison_x = x[(fdf0.split == "poison").to_numpy()]
        conditions = sorted(fdf0.client.unique())

        for seed in args.seeds:
            for agg in args.aggregators:
                for attack in TRAIN_ATTACKS:
                    model = fed_train_attacked(client_data, poison_x, x.shape[1], args.rounds,
                                               args.local_epochs, seed, agg, attack)
                    fdf = fdf0.copy()
                    fdf["score"] = recon_error(model, x)
                    fdf = add_mmas(fdf)
                    reports = site_reports(fdf, fl_ids)

                    cases = [(attack, reports)]
                    if attack == "none":
                        bad = list(reports)
                        bad[ATTACKER] *= 100.0
                        cases.append(("threshold", bad))

                    for att, rep in cases:
                        for rule in ["max", "trim"]:
                            w = warning_level(rep, rule)
                            row, _ = evaluate(fdf, {c: w for c in conditions})
                            row.update({"fold": k + 1, "seed": seed, "aggregator": agg,
                                        "attack": att, "rule": rule, "test_healthy": test_h})
                            rows.append(row)
                    r = rows[-2 if attack != "none" else -4]
                    print(f"fold {k + 1} seed {seed} {agg:8s} {attack:9s}: AUC {r['auc_mmas']:.3f}  "
                          f"healthy rec {r['healthy_recall']:.3f}  damaged rec {r['damaged_recall']:.3f}")

    runs = pd.DataFrame(rows)
    OUT_DIR.mkdir(exist_ok=True)
    runs.to_csv(OUT_DIR / "attack_runs.csv", index=False)

    order_att = ["none", "data", "noise", "signflip", "threshold"]
    order_agg = [a for a in AGGREGATORS if a in args.aggregators]
    pd.set_option("display.width", 140)
    for metric in ["auc_mmas", "healthy_recall", "damaged_recall"]:
        t = (runs[runs.rule == "max"].pivot_table(index="attack", columns="aggregator",
                                                    values=metric, aggfunc="mean")
             .reindex(index=order_att, columns=order_agg).round(3))
        print(f"\n=== {metric} (alarm rule: max) ===")
        print(t)

    print("\n=== Alarm rule: max vs trim (fedavg) ===")
    t = (runs[(runs.aggregator == "fedavg") & runs.attack.isin(["none", "threshold"])]
         .groupby(["attack", "rule"])[["healthy_recall", "damaged_recall", "bal_acc"]].mean().round(3))
    print(t)


if __name__ == "__main__":
    main()

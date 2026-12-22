"""
Export one trained autoencoder for the edge gateway (Phase 5, step 3).

Uses the training code in train_central.py (same fold, normalization,
autoencoder, MMAS and thresholds), then writes everything the gateway
needs to one small JSON file:
  weights, feature order, mean and std per operating condition,
  warning and abnormal thresholds, MMAS length, and the fold metrics.

The FL global model will be written in the same format later.

Usage (from the repo root):
    python scripts/export_model.py                      # fold 1, seed 0, env features
    python scripts/export_model.py --fold 1 --seed 0 --epochs 100 --out models/ae_deploy.json

Fold 1 = test healthy K001, val K002, train K003 to K006.
So K001 and all damaged bearings are unseen data for the demo.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_central as tc        # noqa: E402
from edge_model import EdgeModel  # noqa: E402


def torch_layers(model):
    """List the Linear layers in order, with the activation that follows each one."""
    mods = list(model.enc) + list(model.dec)
    layers = []
    for i, m in enumerate(mods):
        if isinstance(m, nn.Linear):
            act = "relu" if i + 1 < len(mods) and isinstance(mods[i + 1], nn.ReLU) else "none"
            layers.append({"W": m.weight.detach().numpy().astype(float).round(7).tolist(),
                           "b": m.bias.detach().numpy().astype(float).round(7).tolist(),
                           "act": act})
    return layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", choices=list(tc.FEATURE_SETS), default="env")
    ap.add_argument("--fold", type=int, default=1, help="1 to 6")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--out", default="models/ae_deploy.json")
    args = ap.parse_args()

    df = tc.pd.read_csv(tc.FEATURES)
    cols = tc.feature_columns(df, args.features)
    fdf, test_h, val_h, train_h = tc.make_fold(df, args.fold - 1)

    # The edge only knows the operating condition, so each client must be one condition.
    per_client = fdf.groupby("client")["condition"].nunique()
    if (per_client > 1).any():
        raise SystemExit("A client has more than one condition. The edge needs normalization per condition.")

    x = tc.normalize_per_client(fdf, cols)
    tr = (fdf.split == "train").to_numpy()
    model = tc.train_ae(x[tr], args.epochs, args.seed)
    fdf["score"] = tc.recon_error(model, x)
    fdf = tc.add_mmas(fdf)

    ref = fdf[fdf.split.isin(["train", "val"])]
    warning = float(ref.mmas.max())
    abnormal = float(tc.ABNORMAL_FACTOR * warning)

    te = fdf[fdf.split == "test"].copy()
    te["status"] = np.select([te.mmas >= abnormal, te.mmas >= warning], [2, 1], default=0)
    y, pred = te.label.to_numpy(), (te.status >= 1).astype(int).to_numpy()
    metrics = {
        "auc_mmas": float(tc.roc_auc_score(y, te.mmas)),
        "bal_acc": float(tc.balanced_accuracy_score(y, pred)),
        "healthy_recall": float((pred[y == 0] == 0).mean()),
        "damaged_recall": float((pred[y == 1] == 1).mean()),
    }

    # Normalization per condition, same maths as normalize_per_client (train rows, std + 1e-6)
    X = fdf[cols].to_numpy(dtype=np.float32)
    norm = {}
    for cond in sorted(fdf.condition.unique()):
        rows = (fdf.condition == cond).to_numpy()
        trc = rows & tr
        mu = X[trc].mean(axis=0)
        sd = X[trc].std(axis=0) + 1e-6
        norm[cond] = {"mean": mu.astype(float).tolist(), "std": sd.astype(float).tolist()}

    out = {
        "name": f"ae_{args.features}_fold{args.fold}_seed{args.seed}",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": "central (export_model.py)",
        "feature_set": args.features,
        "feature_cols": cols,
        "fold": args.fold, "seed": args.seed, "epochs": args.epochs,
        "train_bearings": train_h, "val_bearing": val_h, "test_healthy": test_h,
        "layers": torch_layers(model),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "norm": norm,
        "n_mmas": tc.N_MMAS,
        "warning_thr": warning,
        "abnormal_thr": abnormal,
        "test_metrics": metrics,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))

    # Check: the numpy edge model gives the same scores as torch
    edge = EdgeModel(path)
    sample = fdf.sample(min(500, len(fdf)), random_state=0)
    feats = sample[cols].to_dict("records")
    edge_scores = np.array([edge.score(f, c) for f, c in zip(feats, sample.condition)])
    max_rel = float(np.max(np.abs(edge_scores - sample.score.to_numpy()) / (sample.score.to_numpy() + 1e-9)))

    print(f"Model     {out['name']}  ({out['n_params']} params, {path.stat().st_size / 1024:.1f} KB JSON)")
    print(f"Fold      train {train_h}, val {val_h}, test healthy {test_h}")
    print(f"Features  {len(cols)}: {', '.join(cols)}")
    print(f"Norm      conditions {list(norm)}")
    print(f"Alarm     warning {warning:.4f}, abnormal {abnormal:.4f}, MMAS {tc.N_MMAS}")
    print("Test      " + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
    print(f"Check     numpy vs torch score, max relative difference {max_rel:.2e}")
    if max_rel > 1e-3:
        raise SystemExit("Edge scores do not match torch scores")
    print(f"Saved     {path.resolve()}")


if __name__ == "__main__":
    main()

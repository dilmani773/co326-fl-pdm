"""
Offline check of a deployable model JSON (central from export_model.py, or FL from fl_server.py).

Scores every window of the fold with the numpy edge model (the same code the gateway runs),
applies the model's own warning and abnormal levels, and reports the test metrics.
This is an experiment step: in a real plant the server would not have these rows.

  python scripts/eval_model.py --model models/fl_global.json --fold 1
  python scripts/eval_model.py --model models/ae_deploy.json --fold 1
  python scripts/eval_model.py --model ... --fold 1 --exclude KA04 KI16 KB24
      (same test set as train_attack.py, which removes its 3 poison bearings)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_central import FEATURES, make_fold, add_mmas  # noqa: E402
from edge_model import EdgeModel                         # noqa: E402


def evaluate(model, fold, exclude=()):
    df = pd.read_csv(FEATURES)
    df = df[~df.bearing.isin(exclude)]
    fdf, test_h, val_h, train_h = make_fold(df, fold - 1)
    X = fdf[model.cols].to_numpy(np.float32)
    scores = np.empty(len(fdf), np.float64)
    for cond in fdf.condition.unique():
        rows = (fdf.condition == cond).to_numpy()
        mu, sd = model.norm[cond]
        V = (X[rows] - mu) / sd
        scores[rows] = np.mean((model.reconstruct(V) - V) ** 2, axis=1)
    fdf["score"] = scores
    fdf = add_mmas(fdf)
    te = fdf[fdf.split == "test"].copy()
    te["status"] = [model.status(m) for m in te.mmas]
    y, pred = te.label.to_numpy(), (te.status >= 1).astype(int).to_numpy()
    metrics = {
        "auc_mmas": float(roc_auc_score(y, te.mmas)),
        "bal_acc": float(balanced_accuracy_score(y, pred)),
        "healthy_recall": float((pred[y == 0] == 0).mean()),
        "damaged_recall": float((pred[y == 1] == 1).mean()),
    }
    per_bearing = (te.groupby("bearing").agg(label=("label", "first"),
                                             detected=("status", lambda s: float((s >= 1).mean())))
                     .sort_values("detected"))
    return metrics, per_bearing, (train_h, val_h, test_h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/fl_global.json")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--out", default="", help="optional JSON file for the metrics")
    ap.add_argument("--exclude", nargs="*", default=[], help="bearings to leave out of the test set")
    args = ap.parse_args()

    model = EdgeModel(args.model)
    metrics, pb, (train_h, val_h, test_h) = evaluate(model, args.fold, args.exclude)
    print(f"Model   {model.name}  (warning {model.warning:.4f}, abnormal {model.abnormal:.4f})")
    print(f"Fold    {args.fold}: train {train_h}, val {val_h}, test healthy {test_h}"
          + (f", excluded {args.exclude}" if args.exclude else ""))
    print("Test    " + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()))
    print("Detection rate per test bearing (lowest first):")
    print(pb.detected.round(3).to_string())
    if args.out:
        Path(args.out).write_text(json.dumps({"model": model.name, "fold": args.fold, **metrics}, indent=1))


if __name__ == "__main__":
    main()

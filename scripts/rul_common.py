"""
Shared parts for remaining useful life (RUL) on NASA C MAPSS (Level 3).

  * 14 sensors that carry degradation (the usual set; the other 7 are flat within a condition)
  * operating condition = altitude setting (0, 10, 20, 25, 35, 42 kft); FD001 and FD003 are all at 0
  * normalization per condition (mean, std of training rows; in FL from site sums)
  * training target: RUL capped at 125 cycles (piecewise linear, as in most C MAPSS work)
  * input: the last 30 cycles of one engine; shorter engines are padded with their first cycle
  * model: small 1D CNN, about 7,000 parameters
"""
import numpy as np
import torch
from torch import nn

SENSORS = [f"x{i}" for i in (2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21)]
WINDOW = 30
RUL_CAP = 125.0


def condition_of(df):
    return df["s1"].round().astype(int).abs()          # 0, 10, 20, 25, 35, 42


def site_stats(df):
    """Per condition: sum, sum of squares, count of the sensor values (what a site sends)."""
    out = {}
    for c, g in df.groupby("cond"):
        x = g[SENSORS].to_numpy(np.float64)
        out[int(c)] = {"sum": x.sum(0), "sumsq": (x ** 2).sum(0), "n": len(x)}
    return out


def merge_stats(reports):
    acc = {}
    for rep in reports:
        for c, s in rep.items():
            a = acc.setdefault(c, {"sum": 0.0, "sumsq": 0.0, "n": 0})
            a["sum"] = a["sum"] + s["sum"]
            a["sumsq"] = a["sumsq"] + s["sumsq"]
            a["n"] += s["n"]
    norm = {}
    for c, a in acc.items():
        mu = a["sum"] / a["n"]
        norm[c] = (mu, np.sqrt(np.maximum(a["sumsq"] / a["n"] - mu ** 2, 0)) + 1e-6)
    return norm


def normalize(df, norm):
    x = df[SENSORS].to_numpy(np.float64).copy()
    for c in df.cond.unique():
        rows = (df.cond == c).to_numpy()
        if int(c) not in norm:
            raise ValueError(f"no normalization for condition {c}")
        mu, sd = norm[int(c)]
        x[rows] = (x[rows] - mu) / sd
    return x.astype(np.float32)


def windows(df, x, last_only=False):
    """Windows of WINDOW cycles per engine. Returns X (n, sensors, WINDOW) and the row index of each end."""
    X, ends = [], []
    for _, idx in df.groupby(["fd", "unit"], sort=False).indices.items():
        seq = x[idx]
        if len(seq) < WINDOW:
            seq = np.vstack([np.repeat(seq[:1], WINDOW - len(seq), axis=0), seq])
            idx = np.concatenate([np.full(WINDOW - len(idx), idx[0]), idx])
        starts = [len(seq) - WINDOW] if last_only else range(len(seq) - WINDOW + 1)
        for s in starts:
            X.append(seq[s:s + WINDOW].T)
            ends.append(idx[s + WINDOW - 1])
    return np.stack(X).astype(np.float32), np.array(ends)


class RULNet(nn.Module):
    def __init__(self, n_in=len(SENSORS)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_in, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 8, 5, padding=2), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(8 * WINDOW, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        return self.head(self.conv(x)).squeeze(-1)


def predict(model, X, batch=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i:i + batch])).numpy())
    return np.clip(np.concatenate(out) * RUL_CAP, 0, None)


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def nasa_score(pred, true):
    """PHM08 score: late predictions cost more than early ones (lower is better)."""
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))

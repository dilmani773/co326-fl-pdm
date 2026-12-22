"""
Shared parts of federated learning over MQTT (Phase 5, step 4).

Topics (plain MQTT, QoS 1, next to the Sparkplug UNS):
  co326/fl/server/status            retained, LWT "offline"
  co326/fl/client/<site>/status     retained, LWT "offline"  (role, bearing, rows)
  co326/fl/cmd                      server -> all clients: stats, norm, train, threshold, done
  co326/fl/reply/<site>             client -> server
  co326/fl/model/latest             retained final model (same JSON as export_model.py);
                                    the Sparkplug gateway loads it from here

Message format: one JSON header line, then (optional) the raw float32 weights.
  b'{"type": "train", ...}\\n' + float32 little endian bytes
So one model update is about 8.1 KB on the wire (2,034 x 4 bytes + a short header).
"""
import json

import numpy as np
import torch

ROOT = "co326/fl"
T_SERVER_STATUS = f"{ROOT}/server/status"
T_CMD = f"{ROOT}/cmd"
T_MODEL = f"{ROOT}/model/latest"


def t_client_status(site):
    return f"{ROOT}/client/{site}/status"


def t_reply(site):
    return f"{ROOT}/reply/{site}"


# ---------- messages ----------
def pack(header, weights=None):
    body = json.dumps(header).encode() + b"\n"
    if weights is not None:
        body += np.asarray(weights, dtype="<f4").tobytes()
    return body


def unpack(payload):
    head, _, rest = payload.partition(b"\n")
    return json.loads(head), (np.frombuffer(rest, dtype="<f4") if rest else None)


# ---------- weights ----------
def flatten(state):
    return np.concatenate([v.detach().cpu().numpy().ravel() for v in state.values()]).astype(np.float32)


def unflatten(flat, template):
    out, i = {}, 0
    for k, v in template.items():
        n = v.numel()
        out[k] = torch.from_numpy(np.array(flat[i:i + n], dtype=np.float32)).reshape(v.shape)
        i += n
    if i != len(flat):
        raise ValueError(f"weight size mismatch: got {len(flat)}, model needs {i}")
    return out


# ---------- federated normalization ----------
def local_stats(X, conditions):
    """Per condition: sum, sum of squares and count. Only these leave the site."""
    out = {}
    for c in sorted(set(conditions)):
        rows = X[np.asarray(conditions) == c].astype(np.float64)
        out[c] = {"sum": rows.sum(0).tolist(), "sumsq": (rows ** 2).sum(0).tolist(), "n": int(len(rows))}
    return out


def merge_stats(reports):
    """Same numbers as mean and std (+1e-6) over the pooled train rows."""
    acc = {}
    for rep in reports:
        for c, s in rep.items():
            a = acc.setdefault(c, {"sum": 0.0, "sumsq": 0.0, "n": 0})
            a["sum"] = a["sum"] + np.asarray(s["sum"])
            a["sumsq"] = a["sumsq"] + np.asarray(s["sumsq"])
            a["n"] += s["n"]
    norm = {}
    for c, a in sorted(acc.items()):
        mu = a["sum"] / a["n"]
        sd = np.sqrt(np.maximum(a["sumsq"] / a["n"] - mu ** 2, 0.0)) + 1e-6
        norm[c] = {"mean": mu.tolist(), "std": sd.tolist(), "n": a["n"]}
    return norm


def apply_norm(X, conditions, norm):
    Xn = np.empty_like(X, dtype=np.float32)
    conditions = np.asarray(conditions)
    for c, v in norm.items():
        rows = conditions == c
        Xn[rows] = (X[rows] - np.asarray(v["mean"], np.float32)) / np.asarray(v["std"], np.float32)
    return Xn


# ---------- aggregation ----------
def aggregate(updates, rule, f=1):
    """updates: list of (n_rows, flat weights). Same rules as train_attack.py:
    fedavg  : mean weighted by row count
    median  : per weight median; with an even count this is the LOWER middle value (like torch.median)
    trimmed : per weight, drop the f highest and f lowest values, then mean
    krum    : pick the one update with the smallest sum of squared distances to its n - f - 2 nearest
    """
    W = np.stack([w for _, w in updates]).astype(np.float64)
    n = len(W)
    if rule == "fedavg":
        cnt = np.array([c for c, _ in updates], dtype=np.float64)
        return (W * (cnt / cnt.sum())[:, None]).sum(0).astype(np.float32)
    if rule == "median":
        return np.sort(W, axis=0)[(n - 1) // 2].astype(np.float32)
    if rule == "trimmed":
        if n <= 2 * f:
            raise ValueError("trimmed mean needs more than 2f updates")
        return np.sort(W, axis=0)[f:n - f].mean(0).astype(np.float32)
    if rule == "krum":
        k = max(1, n - f - 2)
        d = ((W[:, None, :] - W[None, :, :]) ** 2).sum(-1)
        scores = [np.sort(np.delete(d[i], i))[:k].sum() for i in range(n)]
        return W[int(np.argmin(scores))].astype(np.float32)
    raise ValueError(rule)


def alarm_levels(reports, rule, factor=1.5):
    """reports: site -> max MMAS. max = largest report; trim = second largest (as train_attack.py, f = 1)."""
    vals = sorted(reports.values(), reverse=True)
    warning = float(vals[1] if rule == "trim" and len(vals) >= 2 else vals[0])
    return warning, factor * warning

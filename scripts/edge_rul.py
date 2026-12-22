"""
Edge RUL inference (Level 3): the RUL CNN in numpy, so the gateway needs no torch.

  export:  python scripts/edge_rul.py --export models/rul_fedprox_seed0.pt   ->  models/rul_deploy.json
  use:     m = EdgeRUL("models/rul_deploy.json"); t = RULTracker(m); rul = t.update("E1", sensors_dict, cond)
"""
import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
# same values as rul_common.py (that file needs torch, the gateway does not)
SENSORS = ["x2", "x3", "x4", "x7", "x8", "x9", "x11", "x12", "x13", "x14", "x15", "x17", "x20", "x21"]
WINDOW, RUL_CAP = 30, 125


class EdgeRUL:
    def __init__(self, source):
        m = json.loads(Path(source).read_text()) if not isinstance(source, dict) else source
        self.meta = m
        self.name = m["name"]
        self.convs = [(np.asarray(c["W"], np.float32), np.asarray(c["b"], np.float32)) for c in m["convs"]]
        self.dense = [(np.asarray(d["W"], np.float32), np.asarray(d["b"], np.float32), d["act"]) for d in m["dense"]]
        self.norm = {int(k): (np.asarray(v["mean"], np.float32), np.asarray(v["std"], np.float32))
                     for k, v in m["norm"].items()}
        self.warning, self.abnormal = m["warning_rul"], m["abnormal_rul"]

    def predict(self, x):
        """x: normalized window (sensors, WINDOW). Returns RUL in cycles."""
        h = x
        for W, b in self.convs:                      # Conv1d, kernel k, padding k // 2, then ReLU
            k = W.shape[2]
            p = np.pad(h, ((0, 0), (k // 2, k // 2)))
            cols = np.stack([p[:, i:i + h.shape[1]] for i in range(k)], axis=2)   # (in, T, k)
            h = np.maximum(np.einsum("oik,itk->ot", W, cols) + b[:, None], 0)
        h = h.reshape(-1)
        for W, b, act in self.dense:
            h = W @ h + b
            if act == "relu":
                h = np.maximum(h, 0)
        return float(max(h[0] * RUL_CAP, 0.0))

    def status(self, rul):
        return 2 if rul <= self.abnormal else 1 if rul <= self.warning else 0


class RULTracker:
    """Keeps the last WINDOW cycles of each engine; pads with the first cycle until it has enough."""

    def __init__(self, model):
        self.m = model
        self.buf = {}

    def update(self, engine, sensors, cond):
        if int(cond) not in self.m.norm:
            return None
        mu, sd = self.m.norm[int(cond)]
        if isinstance(sensors, dict):
            sensors = [sensors[k] for k in SENSORS]
        v = (np.asarray(sensors, np.float32) - mu) / sd
        d = self.buf.setdefault(engine, deque(maxlen=WINDOW))
        d.append(v)
        rows = list(d)
        rows = [rows[0]] * (WINDOW - len(rows)) + rows
        return self.m.predict(np.stack(rows).T)

    def reset(self, engine):
        self.buf.pop(engine, None)


def export(pt_path, out, warning, abnormal):
    import torch
    from rul_common import RULNet, SENSORS as S2, WINDOW as W2, RUL_CAP as C2
    assert (S2, W2, C2) == (SENSORS, WINDOW, RUL_CAP), "edge_rul.py constants differ from rul_common.py"
    ck = torch.load(pt_path, map_location="cpu")
    net = RULNet()
    net.load_state_dict(ck["state"])
    convs = [{"W": m.weight.detach().numpy().tolist(), "b": m.bias.detach().numpy().tolist()}
             for m in net.conv if isinstance(m, torch.nn.Conv1d)]
    lin = [m for m in net.head if isinstance(m, torch.nn.Linear)]
    dense = [{"W": m.weight.detach().numpy().tolist(), "b": m.bias.detach().numpy().tolist(),
              "act": "relu" if i < len(lin) - 1 else "none"} for i, m in enumerate(lin)]
    norm = {str(k): {"mean": v[0], "std": v[1]} for k, v in ck["norm"].items()}
    out_d = {"name": Path(pt_path).stem, "sensors": SENSORS, "window": WINDOW, "rul_cap": RUL_CAP,
             "convs": convs, "dense": dense, "norm": norm, "warning_rul": warning, "abnormal_rul": abnormal}
    Path(out).write_text(json.dumps(out_d))
    # check numpy against torch on random windows
    m = EdgeRUL(out)
    X = np.random.default_rng(0).normal(size=(50, len(SENSORS), WINDOW)).astype(np.float32)
    with torch.no_grad():
        t = np.clip(net(torch.from_numpy(X)).numpy() * RUL_CAP, 0, None)
    e = np.array([m.predict(x) for x in X])
    print(f"Wrote {out} ({Path(out).stat().st_size / 1024:.0f} KB). numpy vs torch max difference "
          f"{np.abs(e - t).max():.5f} cycles")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="checkpoint from train_rul_fl.py")
    ap.add_argument("--out", default="models/rul_deploy.json")
    ap.add_argument("--warning-rul", type=float, default=50, help="warning when RUL is at or below this")
    ap.add_argument("--abnormal-rul", type=float, default=20, help="abnormal when RUL is at or below this")
    a = ap.parse_args()
    export(a.export, a.out, a.warning_rul, a.abnormal_rul)

"""
Edge inference for the CO326 FL PdM project (Phase 5, step 3).
Used by the gateway now, and by the FL client over MQTT later.

Same steps as training, so edge scores match the offline results:
  features  envelope_features() imported from add_envelope_features.py
  normalize per operating condition, mean and std of the train rows
  score     autoencoder reconstruction MSE (numpy, no torch needed on the Pi)
  MMAS      mean of the last N scores of the same machine and condition
  status    0 normal, 1 warning (MMAS >= warning), 2 abnormal (MMAS >= 1.5 x warning)

Model file: JSON written by export_model.py (and later by the FL server).
"""
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from add_envelope_features import envelope_features, rpm_of  # noqa: E402

STATUS_TEXT = {0: "normal", 1: "warning", 2: "abnormal"}


class EdgeModel:
    def __init__(self, source):
        """source: path to a model JSON file, or the already parsed dict (e.g. from MQTT)."""
        if isinstance(source, dict):
            m, self.path = source, None
        else:
            self.path = Path(source)
            m = json.loads(self.path.read_text())
        self.meta = m
        self.name = m.get("name", self.path.stem if self.path else "model")
        self.cols = m["feature_cols"]
        self.layers = [(np.asarray(L["W"], np.float32), np.asarray(L["b"], np.float32), L["act"])
                       for L in m["layers"]]
        self.norm = {c: (np.asarray(v["mean"], np.float32), np.asarray(v["std"], np.float32))
                     for c, v in m["norm"].items()}
        self.warning = float(m["warning_thr"])
        self.abnormal = float(m["abnormal_thr"])
        self.n_mmas = int(m["n_mmas"])

    @staticmethod
    def features(x, condition):
        return envelope_features(np.asarray(x, np.float64), rpm_of(condition))

    def reconstruct(self, v):
        h = v
        for W, b, act in self.layers:
            h = h @ W.T + b
            if act == "relu":
                h = np.maximum(h, 0.0)
        return h

    def score(self, feats, condition):
        """Returns None if the model has no normalization for this condition."""
        if condition not in self.norm:
            return None
        mu, sd = self.norm[condition]
        v = (np.asarray([feats[c] for c in self.cols], np.float32) - mu) / sd
        return float(np.mean((self.reconstruct(v) - v) ** 2))

    def status(self, mmas):
        return 2 if mmas >= self.abnormal else 1 if mmas >= self.warning else 0


class MMASTracker:
    """Moving average of the score per (machine, condition), like rolling(N, min_periods=1)."""

    def __init__(self, n):
        self.n = n
        self.buf = {}

    def update(self, key, score):
        d = self.buf.setdefault(key, deque(maxlen=self.n))
        d.append(score)
        return float(np.mean(d))

    def reset(self, machine):
        for k in [k for k in self.buf if k[0] == machine]:
            del self.buf[k]

"""
TinyML: int8 version of the autoencoder for a microcontroller (Phase 7+, TinyML).

Same scheme as TensorFlow Lite Micro / CMSIS-NN, done in numpy so no TensorFlow is needed:
  * weights: int8, symmetric, one scale per output neuron
  * bias: int32 (scale = input scale x weight scale)
  * activations: int8, asymmetric (scale + zero point), ranges from calibration data
  * requantization: fixed point (int32 multiplier + shift), same maths as the C code
The input (normalized features) is quantized to int8; the score (reconstruction MSE)
is computed in float from the dequantized output, as the ESP32 S3 has a float unit.

Calibration needs only activation ranges (min, max). In FL each site can send its own
ranges and the server takes the overall min and max, so no raw data leaves a site.
Here the ranges come from the healthy train rows of the fold.

  python scripts/tinyml_quantize.py                    all FL models of the sweep (float32 vs int8)
  python scripts/tinyml_quantize.py --emit-c models/fl_fold1_seed0_median_trim.json
                                                       also writes tinyml/ae_model.h for the C code

Output: results/tinyml_int8.csv and a summary on screen.
"""
import argparse
import glob
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_central import FEATURES, make_fold, add_mmas  # noqa: E402
from edge_model import EdgeModel                         # noqa: E402

OUT = Path("results/tinyml_int8.csv")
C_DIR = Path("tinyml")


# ---------- fixed point helpers (gemmlowp / TFLite, vectorized, int64 safe) ----------
def quantize_multiplier(m):
    """real multiplier m > 0  ->  (int32 M0 in [2^30, 2^31), shift) with m = M0 * 2^(shift - 31)."""
    mant, exp = math.frexp(m)
    q = int(round(mant * (1 << 31)))
    if q == (1 << 31):
        q //= 2
        exp += 1
    return q, exp


def srdhm(a, b):
    """SaturatingRoundingDoublingHighMul for int32 arrays a and scalar/array b."""
    ab = a.astype(np.int64) * np.int64(b)
    nudge = np.where(ab >= 0, np.int64(1 << 30), np.int64(1 - (1 << 30)))
    q = ab + nudge
    res = np.where(q >= 0, q >> 31, -((-q) >> 31))          # divide by 2^31, toward zero
    both_min = (a == -(1 << 31)) & (np.int64(b) == -(1 << 31))
    return np.where(both_min, (1 << 31) - 1, res).astype(np.int64)


def rdbpot(x, exponent):
    """RoundingDivideByPOT (round half away from zero)."""
    exponent = np.asarray(exponent, dtype=np.int64)
    mask = (np.int64(1) << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (x < 0)
    return (x >> exponent) + (remainder > threshold)


def mbqm(x, m0, shift):
    """MultiplyByQuantizedMultiplier: x * m0 * 2^(shift - 31), rounded."""
    shift = np.asarray(shift, dtype=np.int64)
    left = np.maximum(shift, 0)
    right = np.maximum(-shift, 0)
    return rdbpot(srdhm(x * (np.int64(1) << left), m0), right)


def qparams(lo, hi):
    """Asymmetric int8 scale and zero point that cover [lo, hi] (and 0)."""
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    scale = (hi - lo) / 255.0 or 1e-8
    zp = int(round(-128 - lo / scale))
    return scale, int(np.clip(zp, -128, 127))


# ---------- quantized model ----------
class Int8AE:
    def __init__(self, edge: EdgeModel, calib_x, input_margin=1.0):
        """calib_x: normalized float features (rows x 10) used only for activation ranges.
        input_margin: the int8 input range is the calibration range times this factor, so
        machines that differ from the train machines are not clipped (1 = no margin)."""
        self.edge = edge
        acts = [calib_x]
        h = calib_x
        for W, b, act in edge.layers:
            h = h @ W.T + b
            if act == "relu":
                h = np.maximum(h, 0)
            acts.append(h)
        self.in_scale, self.in_zp = qparams(acts[0].min() * input_margin, acts[0].max() * input_margin)
        self.in_lo = (-128 - self.in_zp) * self.in_scale
        self.in_hi = (127 - self.in_zp) * self.in_scale
        self.layers = []
        s_in, zp_in = self.in_scale, self.in_zp
        for i, (W, b, act) in enumerate(edge.layers):
            s_out, zp_out = qparams(acts[i + 1].min(), acts[i + 1].max())
            s_w = np.maximum(np.abs(W).max(axis=1), 1e-12) / 127.0
            qW = np.clip(np.round(W / s_w[:, None]), -127, 127).astype(np.int8)
            qb = np.round(b / (s_in * s_w)).astype(np.int64)
            mult = [quantize_multiplier(s_in * sw / s_out) for sw in s_w]
            self.layers.append({
                "W": qW, "b": qb.astype(np.int32), "m0": np.array([m for m, _ in mult], np.int64),
                "shift": np.array([e for _, e in mult], np.int64), "zp_in": zp_in, "zp_out": zp_out,
                "s_out": s_out, "relu": act == "relu"})
            s_in, zp_in = s_out, zp_out
        self.out_scale, self.out_zp = s_in, zp_in

    def quantize_input(self, v):
        return np.clip(np.round(v / self.in_scale) + self.in_zp, -128, 127).astype(np.int64)

    def forward_q(self, qx):
        """int8 inference on a batch of int8 inputs (as int64). Returns int8 outputs."""
        h = qx
        for L in self.layers:
            acc = (h - L["zp_in"]) @ L["W"].T.astype(np.int64) + L["b"].astype(np.int64)
            out = mbqm(acc, L["m0"], L["shift"]) + L["zp_out"]
            lo = L["zp_out"] if L["relu"] else -128
            h = np.clip(out, lo, 127)
        return h

    def scores(self, V):
        """V: normalized float features. Returns reconstruction MSE per row (float)."""
        q = self.forward_q(self.quantize_input(V))
        rec = (q - self.out_zp) * self.out_scale
        return np.mean((rec - V) ** 2, axis=1)

    def size_bytes(self):
        w = sum(L["W"].size for L in self.layers)
        b = sum(L["b"].size * 4 + L["m0"].size * 4 + L["shift"].size for L in self.layers)
        return w + b

    def macs(self):
        return sum(L["W"].size for L in self.layers)


def normalized(edge, df):
    X = df[edge.cols].to_numpy(np.float32)
    V = np.empty_like(X)
    for cond in df.condition.unique():
        rows = (df.condition == cond).to_numpy()
        mu, sd = edge.norm[cond]
        V[rows] = (X[rows] - mu) / sd
    return V


def int8_levels(fdf, scores, edge):
    """Alarm levels as the sites would report them with the int8 model itself:
    each train site and the val site sends its max MMAS, then the model's rule (trim = second largest)."""
    g = fdf.copy()
    g["score"] = scores
    g = add_mmas(g)
    reports = sorted(g[g.split.isin(["train", "val"])].groupby("bearing")["mmas"].max(), reverse=True)
    rule = edge.meta.get("fl", {}).get("alarm_rule", "max")
    warning = float(reports[1] if rule == "trim" and len(reports) > 1 else reports[0])
    return warning, 1.5 * warning


def metrics(fdf, scores, edge, levels=None):
    g = fdf.copy()
    g["score"] = scores
    g = add_mmas(g)
    te = g[g.split == "test"].copy()
    if levels:
        w, ab = levels
        te["status"] = np.select([te.mmas >= ab, te.mmas >= w], [2, 1], default=0)
    else:
        te["status"] = [edge.status(m) for m in te.mmas]
    y, pred = te.label.to_numpy(), (te.status >= 1).astype(int).to_numpy()
    return te, {"auc_mmas": roc_auc_score(y, te.mmas), "bal_acc": balanced_accuracy_score(y, pred),
                "healthy_recall": float((pred[y == 0] == 0).mean()),
                "damaged_recall": float((pred[y == 1] == 1).mean())}


def evaluate(path, df, margin=1.0):
    edge = EdgeModel(path)
    fold = int(re.search(r"fold(\d+)", Path(path).name).group(1))
    fdf, *_ = make_fold(df, fold - 1)
    V = normalized(edge, fdf)
    q = Int8AE(edge, V[(fdf.split == "train").to_numpy()], margin)
    te_rows = (fdf.split == "test").to_numpy()
    healthy_te = te_rows & (fdf.label == 0).to_numpy()
    clip = lambda rows: float(((V[rows] < q.in_lo) | (V[rows] > q.in_hi)).any(axis=1).mean())

    t = time.perf_counter()
    s_f = np.mean((edge.reconstruct(V) - V) ** 2, axis=1)
    t_f = (time.perf_counter() - t) / len(V) * 1e6
    t = time.perf_counter()
    s_q = q.scores(V)
    t_q = (time.perf_counter() - t) / len(V) * 1e6

    te_f, m_f = metrics(fdf, s_f, edge)
    te_q, m_q = metrics(fdf, s_q, edge)                       # int8 with the float32 alarm levels
    lv = int8_levels(fdf, s_q, edge)
    te_r, m_r = metrics(fdf, s_q, edge, lv)                   # int8 with its own alarm levels
    row = {"model": edge.name, "fold": fold, "input_margin": margin,
           "clipped_healthy_test_pct": round(100 * clip(healthy_te), 1),
           "clipped_damaged_test_pct": round(100 * clip(te_rows & ~healthy_te), 1),
           "float32_bytes": sum(W.size + b.size for W, b, _ in edge.layers) * 4,
           "int8_bytes": q.size_bytes(), "macs": q.macs(),
           "score_rel_err_median": float(np.median(np.abs(s_q - s_f) / (s_f + 1e-9))),
           "score_corr": float(np.corrcoef(s_f, s_q)[0, 1]),
           "status_agreement": float((te_f.status.to_numpy() == te_q.status.to_numpy()).mean()),
           "status_agreement_own_levels": float((te_f.status.to_numpy() == te_r.status.to_numpy()).mean()),
           "warning_float32": edge.warning, "warning_int8_own": lv[0],
           "us_per_window_float_numpy": round(t_f, 3), "us_per_window_int8_numpy": round(t_q, 3)}
    row.update({f"{k}_float32": v for k, v in m_f.items()})
    row.update({f"{k}_int8": v for k, v in m_q.items()})
    row.update({f"{k}_int8own": v for k, v in m_r.items()})
    return row, q, V, s_q


# ---------- C export ----------
def emit_c(q: Int8AE, V, s_q, name):
    C_DIR.mkdir(exist_ok=True)
    e = q.edge
    lines = [f"/* {name}: int8 autoencoder made by scripts/tinyml_quantize.py. Do not edit. */",
             "#ifndef AE_MODEL_H", "#define AE_MODEL_H", "#include <stdint.h>", '#include "ae_int8.h"', "",
             f"#define AE_N_IN {len(e.cols)}", f"#define AE_N_LAYERS {len(q.layers)}",
             f"#define AE_N_COND {len(e.norm)}",
             f"static const float AE_IN_SCALE = {q.in_scale:.9g}f;", f"static const int32_t AE_IN_ZP = {q.in_zp};",
             f"static const float AE_OUT_SCALE = {q.out_scale:.9g}f;", f"static const int32_t AE_OUT_ZP = {q.out_zp};",
             "/* conditions: " + ", ".join(f"{i}={c}" for i, c in enumerate(e.norm)) + " */"]
    lines.append("static const float AE_NORM_MEAN[AE_N_COND][AE_N_IN] = {" + ",".join(
        "{" + ",".join(f"{x:.9g}f" for x in e.norm[c][0]) + "}" for c in e.norm) + "};")
    lines.append("static const float AE_NORM_STD[AE_N_COND][AE_N_IN] = {" + ",".join(
        "{" + ",".join(f"{x:.9g}f" for x in e.norm[c][1]) + "}" for c in e.norm) + "};")
    for i, L in enumerate(q.layers):
        o, n = L["W"].shape
        lines += [f"/* layer {i}: {n} -> {o}{' + ReLU' if L['relu'] else ''} */",
                  f"static const int8_t AE_W{i}[{o * n}] = {{{','.join(str(int(x)) for x in L['W'].ravel())}}};",
                  f"static const int32_t AE_B{i}[{o}] = {{{','.join(str(int(x)) for x in L['b'])}}};",
                  f"static const int32_t AE_M{i}[{o}] = {{{','.join(str(int(x)) for x in L['m0'])}}};",
                  f"static const int8_t AE_S{i}[{o}] = {{{','.join(str(int(x)) for x in L['shift'])}}};"]
    lines.append("static const ae_layer_t AE_LAYERS[AE_N_LAYERS] = {" + ",".join(
        f"{{{L['W'].shape[1]},{L['W'].shape[0]},AE_W{i},AE_B{i},AE_M{i},AE_S{i},{L['zp_in']},{L['zp_out']},{int(L['relu'])}}}"
        for i, L in enumerate(q.layers)) + "};")
    lines += [f"static const float AE_WARNING = {e.warning:.9g}f;", f"static const float AE_ABNORMAL = {e.abnormal:.9g}f;",
              f"#define AE_N_MMAS {e.n_mmas}", "#endif"]
    hdr = C_DIR / "ae_model.h"
    hdr.write_text("\n".join(lines) + "\n")
    # test vectors: normalized inputs and the Python int8 scores
    tv = C_DIR / "test_vectors.csv"
    with tv.open("w") as f:
        for v, s in zip(V[:2000], s_q[:2000]):
            f.write(",".join(f"{x:.9g}" for x in v) + f",{s:.9g}\n")
    print(f"Wrote {hdr} ({hdr.stat().st_size / 1024:.1f} KB source) and {tv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None,
                    help="model JSON files (default: models/fl_fold*_seed*_median_trim.json)")
    ap.add_argument("--emit-c", default="", help="also write C code for this model")
    ap.add_argument("--input-margin", type=float, nargs="+", default=[1.0],
                    help="one or more input range factors to compare, e.g. 1 2 3; the C code uses the last one")
    a = ap.parse_args()
    paths = a.models or sorted(glob.glob("models/fl_fold*_seed*_median_trim.json"))
    if not paths:
        sys.exit("No models found. Run the FL sweep first, or give --models.")
    df = pd.read_csv(FEATURES)

    rows = []
    for margin in a.input_margin:
        print(f"\n--- input margin {margin:g} ---")
        for p in paths:
            row, q, V, s_q = evaluate(p, df, margin)
            rows.append(row)
            print(f"{row['model']:30s} AUC {row['auc_mmas_float32']:.3f} -> {row['auc_mmas_int8']:.3f}  "
                  f"healthy rec {row['healthy_recall_float32']:.3f} -> {row['healthy_recall_int8']:.3f} "
                  f"(own levels {row['healthy_recall_int8own']:.3f})  agreement {row['status_agreement']:.3f}  "
                  f"clipped healthy test {row['clipped_healthy_test_pct']}%")
            if a.emit_c and margin == a.input_margin[-1] and Path(p).resolve() == Path(a.emit_c).resolve():
                emit_c(q, V, s_q, row["model"])
    if a.emit_c and Path(a.emit_c).resolve() not in [Path(p).resolve() for p in paths]:
        row, q, V, s_q = evaluate(a.emit_c, df, a.input_margin[-1])
        emit_c(q, V, s_q, row["model"])

    allr = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    allr.to_csv(OUT, index=False)
    for margin, r in allr.groupby("input_margin", sort=False):
        print(f"\n=== float32 vs int8 over {len(r)} models, input margin {margin:g} (means) ===")
        print(f"size            {r.float32_bytes.iloc[0]} B float32 -> {r.int8_bytes.iloc[0]} B int8 "
              f"({r.float32_bytes.iloc[0] / r.int8_bytes.iloc[0]:.1f}x smaller), {r.macs.iloc[0]} MACs per window")
        print(f"{'':15s} {'float32':>8s} {'int8, float levels':>19s} {'int8, own levels':>17s}")
        for k in ("auc_mmas", "bal_acc", "healthy_recall", "damaged_recall"):
            d1 = r[f"{k}_int8"] - r[f"{k}_float32"]
            d2 = r[f"{k}_int8own"] - r[f"{k}_float32"]
            print(f"{k:15s} {r[f'{k}_float32'].mean():8.3f} {r[f'{k}_int8'].mean():9.3f} ({d1.mean():+.3f}) "
                  f"{r[f'{k}_int8own'].mean():9.3f} ({d2.mean():+.3f})   max abs diff {d1.abs().max():.3f} / {d2.abs().max():.3f}")
        print(f"status agreement  float levels {r.status_agreement.mean():.4f} (min {r.status_agreement.min():.4f}), "
              f"own levels {r.status_agreement_own_levels.mean():.4f} (min {r.status_agreement_own_levels.min():.4f})")
        print(f"score corr       {r.score_corr.mean():.5f}, median relative score error {r.score_rel_err_median.mean():.4f}")
        print(f"clipped inputs   healthy test {r.clipped_healthy_test_pct.mean():.1f}% "
              f"(max {r.clipped_healthy_test_pct.max():.1f}%), damaged test {r.clipped_damaged_test_pct.mean():.1f}%")
    print(f"\nResults: {OUT}")


if __name__ == "__main__":
    main()

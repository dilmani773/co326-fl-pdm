"""
Federated learning client over MQTT (Phase 5, step 4). Runs at one site (gateway).

The site holds its own healthy history (here: the rows of one bearing from
features.csv, as the gateway would have stored them). Raw data never leaves:
  stats      -> sends sum, sum of squares and count per condition
  train      -> trains the global model on its rows (train_fl.local_train), sends weights
  threshold  -> sends only its max MMAS with the final model
Roles: "train" sites train and report a threshold; the "val" site only reports a threshold.

  python scripts/fl_client.py --site site1 --bearing K003
  python scripts/fl_client.py --site val --bearing K002 --role val
  python scripts/fl_client.py --site site1 --bearing K003 --drop-rate 0.3   (skips 30% of rounds)
"""
import argparse
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl_common as fc                                                # noqa: E402
import mqtt_security                                                  # noqa: E402
from train_central import AutoEncoder, feature_columns, recon_error, add_mmas  # noqa: E402
from train_fl import local_train                                      # noqa: E402

FEATURES = Path("data/processed/features.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--bearing", required=True, help="the machine whose history this site holds")
    ap.add_argument("--role", choices=["train", "val"], default="train")
    ap.add_argument("--features", default="env")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-rate", type=float, default=0.0, help="chance to skip a training round")
    args = ap.parse_args()

    df = pd.read_csv(FEATURES)
    cols = feature_columns(df, args.features)
    mine = df[df.bearing == args.bearing].sort_values(["condition", "rep", "window"]).reset_index(drop=True)
    if mine.empty:
        raise SystemExit(f"[{args.site}] no rows for bearing {args.bearing}")
    if (mine.label != 0).any():
        raise SystemExit(f"[{args.site}] {args.bearing} is not healthy; FL sites train on healthy history only")
    X = mine[cols].to_numpy(np.float32)
    conds = mine.condition.to_numpy()

    site_idx = int("".join(ch for ch in args.site if ch.isdigit()) or 0)
    torch.manual_seed(args.seed * 100 + site_idx)
    gen = torch.Generator().manual_seed(args.seed * 100 + site_idx)
    rng = random.Random(args.seed * 1000 + site_idx)
    template = AutoEncoder(len(cols)).state_dict()
    # Warm up torch once, so the first round is not slow (and not late for the round timeout)
    local_train(AutoEncoder(len(cols)), np.zeros((8, len(cols)), np.float32), 1,
                torch.Generator().manual_seed(0))
    state = {"norm": None, "session": None, "done": threading.Event()}

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"fl-{args.site}")
    status = {"site": args.site, "role": args.role, "bearing": args.bearing, "rows": int(len(mine))}
    c.will_set(fc.t_client_status(args.site), fc.pack({**status, "state": "offline"}), qos=1, retain=True)

    def reply(header, weights=None):
        header.update({"site": args.site, "session": state["session"]})
        c.publish(fc.t_reply(args.site), fc.pack(header, weights), qos=1)

    def on_connect(cl, u, f, rc, p):
        cl.subscribe(fc.T_CMD, qos=1)
        cl.publish(fc.t_client_status(args.site), fc.pack({**status, "state": "online"}), qos=1, retain=True)
        print(f"[{args.site}] online: role {args.role}, bearing {args.bearing}, {len(mine)} rows", flush=True)

    def on_message(cl, u, msg):
        h, w = fc.unpack(msg.payload)
        t = h["type"]
        state["session"] = h.get("session")
        if t == "stats" and args.role == "train":
            reply({"type": "stats", "stats": fc.local_stats(X, conds), "cols": cols})
        elif t == "norm":
            state["norm"] = h["norm"]
        elif t == "train" and args.role == "train":
            if args.site not in h.get("sites", [args.site]):
                return
            if rng.random() < args.drop_rate:
                print(f"[{args.site}] round {h['round']}: dropped (simulated)", flush=True)
                return
            t0 = time.perf_counter()
            Xn = fc.apply_norm(X, conds, state["norm"])
            model = AutoEncoder(len(cols))
            model.load_state_dict(fc.unflatten(w, template))
            gparams = [p.detach().clone() for p in model.parameters()]
            local_train(model, Xn, h["local_epochs"], gen, h.get("mu", 0.0), gparams)
            reply({"type": "update", "round": h["round"], "n": int(len(Xn)),
                   "train_s": round(time.perf_counter() - t0, 3)}, fc.flatten(model.state_dict()))
            print(f"[{args.site}] round {h['round']}: trained {h['local_epochs']} epochs "
                  f"on {len(Xn)} rows in {time.perf_counter() - t0:.2f} s", flush=True)
        elif t == "threshold":
            Xn = fc.apply_norm(X, conds, state["norm"])
            model = AutoEncoder(len(cols))
            model.load_state_dict(fc.unflatten(w, template))
            g = mine.copy()
            g["score"] = recon_error(model, Xn)
            mm = float(add_mmas(g)["mmas"].max())
            reply({"type": "threshold", "max_mmas": mm})
            print(f"[{args.site}] threshold report: max MMAS {mm:.4f}", flush=True)
        elif t == "done":
            state["done"].set()

    c.on_connect = on_connect
    c.on_message = on_message
    c.connect(args.host, mqtt_security.setup(c, args.site, args.port), keepalive=30)
    c.loop_start()
    try:
        while not state["done"].wait(0.5):
            pass
        print(f"[{args.site}] server says done", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        c.publish(fc.t_client_status(args.site), fc.pack({**status, "state": "offline"}),
                  qos=1, retain=True).wait_for_publish(2)
        c.disconnect()
        c.loop_stop()


if __name__ == "__main__":
    main()

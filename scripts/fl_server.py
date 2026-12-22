"""
Federated learning server over MQTT (Phase 5, step 4).

Steps (only weights, statistics and single numbers travel; no raw data):
  1. wait for the sites      co326/fl/client/<site>/status (retained, LWT)
  2. normalization           each train site sends sum, sumsq, count per condition
  3. R rounds                send global weights, wait for updates (timeout), aggregate
                             (fedavg = weighted mean, median = per weight median)
  4. alarm levels            every site (train and val) sends its max MMAS;
                             max rule, or trim rule = drop the largest report
  5. publish                 models/fl_global.json and retained co326/fl/model/latest
                             (same format as export_model.py; the gateway loads it)

  python scripts/fl_server.py --sites site1 site2 site3 site4 --val-site val
  python scripts/fl_server.py ... --rounds 10 --local-epochs 10 --agg median --alarm-rule trim
"""
import argparse
import csv
import json
import queue
import sys
import time
from pathlib import Path

import paho.mqtt.client as mqtt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fl_common as fc                         # noqa: E402
import mqtt_security                           # noqa: E402
from train_central import AutoEncoder, N_MMAS  # noqa: E402
from export_model import torch_layers          # noqa: E402

class Server:
    def __init__(self, a):
        self.a = a
        self.q = queue.Queue()
        self.sites = {}                       # site -> status header
        self.session = int(time.time())
        self.bytes_out = self.bytes_in = 0
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="fl-server")
        self.c.will_set(fc.T_SERVER_STATUS, fc.pack({"state": "offline"}), qos=1, retain=True)
        self.c.on_connect = self.on_connect
        self.c.on_message = self.on_message

    def on_connect(self, c, u, f, rc, p):
        c.subscribe([(f"{fc.ROOT}/client/+/status", 1), (f"{fc.ROOT}/reply/+", 1)])
        c.publish(fc.T_SERVER_STATUS, fc.pack({"state": "online", "session": self.session}), qos=1, retain=True)

    def on_message(self, c, u, msg):
        h, w = fc.unpack(msg.payload)
        if msg.topic.endswith("/status"):
            self.sites[h["site"]] = h
            print(f"[server] site {h['site']} {h['state']} (role {h['role']}, {h['bearing']}, {h['rows']} rows)",
                  flush=True)
        elif h.get("session") == self.session:
            self.bytes_in += len(msg.payload)
            self.q.put((h, w))

    def send(self, header, weights=None, fanout=1):
        header["session"] = self.session
        body = fc.pack(header, weights)
        self.c.publish(fc.T_CMD, body, qos=1)
        self.bytes_out += len(body) * fanout   # the broker copies it to each subscribed site
        return len(body)

    def collect(self, mtype, expect, timeout, rnd=None):
        got, end = {}, time.time() + timeout
        while len(got) < len(expect) and time.time() < end:
            try:
                h, w = self.q.get(timeout=max(0.01, end - time.time()))
            except queue.Empty:
                break
            if h["type"] == mtype and h["site"] in expect and (rnd is None or h.get("round") == rnd):
                got[h["site"]] = (h, w)
        return got

    def wait_sites(self, names, timeout):
        end = time.time() + timeout
        while time.time() < end:
            if all(self.sites.get(s, {}).get("state") == "online" for s in names):
                return True
            time.sleep(0.2)
        return False

    def run(self):
        a = self.a
        self.c.connect(a.host, mqtt_security.setup(self.c, "fl-server", a.port), keepalive=30)
        self.c.loop_start()
        train_sites = list(a.sites)
        all_sites = train_sites + ([a.val_site] if a.val_site else [])
        print(f"[server] session {self.session}, waiting for sites {all_sites}", flush=True)
        if not self.wait_sites(all_sites, a.join_timeout):
            missing = [s for s in all_sites if self.sites.get(s, {}).get("state") != "online"]
            print(f"[server] sites not online after {a.join_timeout} s: {missing}", flush=True)
            train_sites = [s for s in train_sites if s not in missing]
            all_sites = [s for s in all_sites if s not in missing]
            if len(train_sites) < a.min_clients:
                raise SystemExit("[server] not enough train sites")

        # 2. federated normalization
        self.send({"type": "stats"}, fanout=len(all_sites))
        got = self.collect("stats", set(train_sites), a.round_timeout)
        col_sets = {tuple(h["cols"]) for h, _ in got.values()}
        if len(col_sets) != 1:
            raise SystemExit(f"[server] sites use different feature columns: {col_sets}")
        cols = list(col_sets.pop())
        norm = fc.merge_stats([h["stats"] for h, _ in got.values()])
        self.send({"type": "norm", "norm": norm}, fanout=len(all_sites))
        print(f"[server] normalization from {sorted(got)}: conditions {list(norm)}", flush=True)

        # 3. training rounds
        torch.manual_seed(a.seed)
        d = len(next(iter(norm.values()))["mean"])
        model = AutoEncoder(d)
        template = model.state_dict()
        weights = fc.flatten(template)
        log = []
        for r in range(1, a.rounds + 1):
            t0 = time.time()
            out0 = self.bytes_out
            in0 = self.bytes_in
            self.send({"type": "train", "round": r, "local_epochs": a.local_epochs, "mu": a.mu,
                       "sites": train_sites}, weights, fanout=len(train_sites))
            got = self.collect("update", set(train_sites), a.round_timeout, rnd=r)
            if len(got) >= max(a.min_clients, 3 if a.agg == "trimmed" else 1):
                weights = fc.aggregate([(h["n"], w) for h, w in got.values()], a.agg)
                note = ""
            else:
                note = " (too few updates, global model kept)"
            row = {"round": r, "updates": len(got), "sites": " ".join(sorted(got)),
                   "seconds": round(time.time() - t0, 2),
                   "bytes_down": self.bytes_out - out0, "bytes_up": self.bytes_in - in0}
            log.append(row)
            print(f"[server] round {r}: {len(got)}/{len(train_sites)} updates {sorted(got)} "
                  f"{row['seconds']} s, down {row['bytes_down'] / 1024:.1f} KB, "
                  f"up {row['bytes_up'] / 1024:.1f} KB{note}", flush=True)

        # 4. alarm levels from max MMAS reports
        self.send({"type": "threshold"}, weights, fanout=len(all_sites))
        got = self.collect("threshold", set(all_sites), a.round_timeout)
        reports = {s: h["max_mmas"] for s, (h, _) in got.items()}
        warning, abnormal = fc.alarm_levels(reports, a.alarm_rule)
        print(f"[server] max MMAS reports {({k: round(v, 4) for k, v in reports.items()})}", flush=True)
        print(f"[server] {a.alarm_rule} rule: warning {warning:.4f}, abnormal {abnormal:.4f}", flush=True)

        # 5. build and publish the model
        model.load_state_dict(fc.unflatten(weights, template))
        name = a.name or f"fl_{a.agg}_{a.alarm_rule}_r{a.rounds}e{a.local_epochs}"
        out = {
            "name": name, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "federated over MQTT (fl_server.py)",
            "feature_cols": cols,
            "layers": torch_layers(model), "n_params": int(sum(p.numel() for p in model.parameters())),
            "norm": {k: {"mean": v["mean"], "std": v["std"]} for k, v in norm.items()},
            "n_mmas": N_MMAS, "warning_thr": warning, "abnormal_thr": abnormal,
            "fl": {"rounds": a.rounds, "local_epochs": a.local_epochs, "agg": a.agg, "mu": a.mu,
                   "alarm_rule": a.alarm_rule, "train_sites": {s: self.sites[s]["bearing"] for s in train_sites},
                   "val_site": {a.val_site: self.sites[a.val_site]["bearing"]} if a.val_site in self.sites else {},
                   "threshold_reports": reports, "seed": a.seed,
                   "bytes_down": self.bytes_out, "bytes_up": self.bytes_in},
        }
        path = Path(a.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        body = json.dumps(out)
        path.write_text(body)
        self.c.publish(fc.T_MODEL, body, qos=1, retain=True).wait_for_publish(5)
        self.send({"type": "done"}, fanout=len(all_sites))

        log_path = Path(a.log)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(log[0]))
            wr.writeheader()
            wr.writerows(log)
        total = self.bytes_out + self.bytes_in
        print(f"[server] traffic: down {self.bytes_out / 1024:.1f} KB, up {self.bytes_in / 1024:.1f} KB, "
              f"total {total / 1024 / 1024:.3f} MB", flush=True)
        print(f"[server] model saved to {path} and published (retained) on {fc.T_MODEL}", flush=True)
        print(f"[server] round log saved to {log_path}", flush=True)
        time.sleep(0.5)
        self.c.publish(fc.T_SERVER_STATUS, fc.pack({"state": "idle", "session": self.session}),
                       qos=1, retain=True).wait_for_publish(2)
        self.c.disconnect()
        self.c.loop_stop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", nargs="+", required=True, help="train site names")
    ap.add_argument("--val-site", default="", help="site that only reports a threshold")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=10)
    ap.add_argument("--agg", choices=["fedavg", "median", "trimmed", "krum"], default="median")
    ap.add_argument("--alarm-rule", choices=["max", "trim"], default="trim")
    ap.add_argument("--mu", type=float, default=0.0, help="FedProx mu (0 = off)")
    ap.add_argument("--min-clients", type=int, default=2)
    ap.add_argument("--round-timeout", type=float, default=60)
    ap.add_argument("--join-timeout", type=float, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default="models/fl_global.json")
    ap.add_argument("--log", default="results/fl_mqtt_rounds.csv")
    Server(ap.parse_args()).run()


if __name__ == "__main__":
    main()

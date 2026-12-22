"""
Sparkplug B edge gateway for the CO326 FL PdM project (Phase 5, step 2).

Plays the Raspberry Pi gateway as a normal Python process.
  Machine side : subscribes to the plain MQTT topics from machine_sim.py
                 co326/<site>/<machine>/vibration and /status
                 (stands in for the local sensor link, e.g. ADXL355 over SPI)
  Plant side   : publishes Sparkplug B (Eclipse Tahu) to the UNS
                 spBv1.0/<group>/NBIRTH/<node>
                 spBv1.0/<group>/DBIRTH/<node>/<machine>
                 spBv1.0/<group>/DDATA/<node>/<machine>
                 spBv1.0/<group>/DDEATH/<node>/<machine>
                 spBv1.0/<group>/NDEATH/<node>          (MQTT Last Will)
  Commands     : NCMD "Node Control/Rebirth"        -> resend all births
                 DCMD "Device Control/Reset MMAS"   -> clear the MMAS history of that machine
                 DCMD "Device Control/Rebirth"      -> resend that machine's DBIRTH
                 DCMD "Device Control/Maintenance"  -> true/false; alarms of that machine are held
                                                       (Health/Status 3 = maintenance) until set false
                 DCMD "Device Control/Learn Baseline" -> learn this machine's own healthy level from the
                                                       next --baseline-windows windows (Level 3)
                 DCMD "Device Control/Clear Baseline" -> back to the global levels of the model

Level 3, engines: co326/<site>/<engine>/cycle (engine_sim.py, NASA C MAPSS) is a second kind of
device. For it the gateway runs the federated RUL CNN (edge_rul.py) on the last 30 cycles and
publishes Health/RUL; Health/Status is warning when RUL <= warning_rul, abnormal when <= abnormal_rul.

Per window the gateway computes (step 3): quick stats, the 10 envelope
features, the autoencoder score, MMAS and the alarm status, using the
model file from export_model.py (see edge_model.py).

  python scripts/spb_gateway.py
  python scripts/spb_gateway.py --model models/ae_deploy.json
  python scripts/spb_gateway.py --no-model          (stats only)

New models: the gateway also listens on co326/fl/model/latest (retained).
When the FL server publishes a model there, the gateway loads it, resets
MMAS and sends new births, so the plant sees the new model name and levels.
"""
import argparse
import base64
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import paho.mqtt.client as mqtt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tahu"))
import sparkplug_b as spb                      # noqa: E402  (Eclipse Tahu core)
from sparkplug_b import MetricDataType as DT   # noqa: E402
from sparkplug_b_pb2 import Payload            # noqa: E402
from edge_model import EdgeModel, MMASTracker, STATUS_TEXT  # noqa: E402
from edge_rul import EdgeRUL, RULTracker                    # noqa: E402
import mqtt_security                                         # noqa: E402

# Metric map: name -> (alias, datatype). Aliases are announced in BIRTH,
# then DDATA sends only the alias, which keeps messages small.
NODE_METRICS = {
    "Node Control/Rebirth": (1, DT.Boolean),
    "Node Info/Machines": (2, DT.Int32),
    "Node Info/Version": (3, DT.String),
}
DEVICE_METRICS = {
    "Vibration/RMS": (10, DT.Float),
    "Vibration/Peak": (11, DT.Float),
    "Vibration/Crest": (12, DT.Float),
    "Vibration/Kurtosis": (13, DT.Float),
    "Window/Seq": (14, DT.Int64),
    "Window/Samples": (15, DT.Int32),
    "Window/Missed": (16, DT.Int32),
    "Link/DelayMs": (17, DT.Float),
    "Machine/Condition": (18, DT.String),
    "Edge/ProcessMs": (19, DT.Float),
}
CONTROL_METRICS = {  # writable by DCMD, announced in DBIRTH (Phase 6)
    "Device Control/Reset MMAS": (50, DT.Boolean),
    "Device Control/Rebirth": (51, DT.Boolean),
    "Device Control/Maintenance": (52, DT.Boolean),
    "Device Control/Learn Baseline": (53, DT.Boolean),
    "Device Control/Clear Baseline": (54, DT.Boolean),
}
HEALTH_METRICS = {  # only when a model is loaded
    "Health/Score": (40, DT.Float),
    "Health/MMAS": (41, DT.Float),
    "Health/Status": (42, DT.Int32),        # 0 normal, 1 warning, 2 abnormal, 3 maintenance
    "Health/WarningLevel": (43, DT.Float),  # level in use: global, or learned for this machine
    "Health/Learning": (44, DT.Boolean),    # true while the baseline is being learned
}
ENGINE_METRICS = {  # Level 3: turbofan engines (C MAPSS), one message per cycle
    "Engine/Cycle": (60, DT.Int32),
    "Engine/Condition": (61, DT.Int32),
    "Health/RUL": (62, DT.Float),
    "Health/Status": (42, DT.Int32),
    "Sim/TrueRUL": (63, DT.Float),          # from the simulator, only to compare on the dashboard
    "Link/DelayMs": (17, DT.Float),
    "Edge/ProcessMs": (19, DT.Float),
}
DEVICE_PROPS = {  # sent in DBIRTH only
    "Properties/SampleRateHz": (20, DT.Int32),
    "Properties/Unit": (21, DT.String),
    "Properties/Sensor": (22, DT.String),
    "Properties/Model": (23, DT.String),
    "Properties/WarningThr": (24, DT.Float),
    "Properties/AbnormalThr": (25, DT.Float),
    "Properties/Kind": (26, DT.String),      # bearing or engine
}
FEATURE_ALIAS0 = 30   # Features/<name> get aliases 30, 31, ...
VERSION = "level3"


def now_ms():
    return int(time.time() * 1000)


def window_stats(x):
    x = x.astype(np.float64)
    xc = x - x.mean()
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    m2 = float(np.mean(xc ** 2))
    kurt = float(np.mean(xc ** 4) / m2 ** 2) if m2 > 0 else 0.0
    return {"Vibration/RMS": rms, "Vibration/Peak": peak,
            "Vibration/Crest": peak / rms if rms > 0 else 0.0, "Vibration/Kurtosis": kurt}


class Gateway:
    def __init__(self, args):
        self.a = args
        self.base = f"spBv1.0/{args.group}"
        self.lock = threading.Lock()
        self.node_born = False
        self.devices = {}   # machine -> {"born": bool, "last_seq": int, "missed": int, "fs": int}
        self.bd_seq = 0
        # bdSeq must change from one session to the next, also across restarts,
        # so keep the next value in a small state file.
        self.state_file = Path(__file__).resolve().parents[1] / "state" / f"bdseq_{args.group}_{args.node}.txt"
        try:
            spb.bdSeq = int(self.state_file.read_text()) % 256
        except (OSError, ValueError):
            spb.bdSeq = 0
        self.stats = {"ddata": 0, "bytes": 0}
        self.stopping = False

        self.model = None
        if not args.no_model:
            if Path(args.model).exists():
                self.model = EdgeModel(args.model)
                print(f"[gw] model {self.model.name}: {len(self.model.cols)} features, "
                      f"warning {self.model.warning:.4f}, abnormal {self.model.abnormal:.4f}, "
                      f"conditions {list(self.model.norm)}")
            else:
                print(f"[gw] no model at {args.model}, sending stats only (run export_model.py)")
        self.use_model(self.model)
        self.rul = None
        if args.rul_model and Path(args.rul_model).exists():
            self.rul = EdgeRUL(args.rul_model)
            print(f"[gw] RUL model {self.rul.name}: warning at RUL <= {self.rul.warning:g}, "
                  f"abnormal at RUL <= {self.rul.abnormal:g} cycles")
        elif args.rul_model:
            print(f"[gw] no RUL model at {args.rul_model}, engines send cycles only (run edge_rul.py --export)")
        self.rul_tracker = RULTracker(self.rul) if self.rul else None
        # learned per machine levels: {machine: {condition: warning}}, kept across restarts
        self.base_file = Path(__file__).resolve().parents[1] / "state" / f"baselines_{args.group}_{args.node}.json"
        try:
            saved = json.loads(self.base_file.read_text())
            self.baselines = saved["levels"] if saved.get("model") == (self.model.name if self.model else None) else {}
        except (OSError, ValueError, KeyError):
            self.baselines = {}
        if self.baselines:
            print(f"[gw] learned levels loaded for {sorted(self.baselines)}")
        self.learning = {}   # machine -> {condition: [mmas, ...]}
        self.warned = set()
        # Persistent session (clean_session False) + QoS 1 subscription: while the gateway is
        # offline, the broker keeps the machine windows for it (store and forward, Phase 7).
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"spb-{args.group}-{args.node}",
                             clean_session=not args.persistent_session)
        self.c.on_connect = self.on_connect
        self.c.on_disconnect = self.on_disconnect
        self.c.on_message = self.on_message
        self.c.reconnect_delay_set(min_delay=1, max_delay=2)
        self.arm_death()

    def use_model(self, model):
        self.model = model
        self.mmas = MMASTracker(model.n_mmas if model else 10)
        self.metrics = dict(DEVICE_METRICS)
        if model:
            for i, c in enumerate(model.cols):
                self.metrics[f"Features/{c}"] = (FEATURE_ALIAS0 + i, DT.Float)
            self.metrics.update(HEALTH_METRICS)
        self.engine_metrics = dict(ENGINE_METRICS)
        for d in self.devices.values() if hasattr(self, "devices") else []:
            d["status"] = None
        if getattr(self, "baselines", None):
            print("[gw] new model: learned levels cleared (they belong to the old model's scores)")
            self.baselines, self.learning = {}, {}
            self.save_baselines()

    def save_baselines(self):
        self.base_file.parent.mkdir(exist_ok=True)
        self.base_file.write_text(json.dumps({"model": self.model.name if self.model else None,
                                              "levels": self.baselines}, indent=1))

    def levels(self, m, cond):
        """(warning, abnormal) for this machine and condition: learned if there is one, else global."""
        learned = self.baselines.get(m, {}).get(cond)
        if learned is None:
            return self.model.warning, self.model.abnormal
        w = max(self.model.warning, learned) if self.a.baseline_policy == "raise" else learned
        return w, 1.5 * w

    def metrics_for(self, m):
        return self.engine_metrics if self.devices[m].get("kind") == "engine" else self.metrics

    def load_model_message(self, body):
        if self.a.no_model or not body:
            return
        m = EdgeModel(json.loads(body))
        if self.model and m.name == self.model.name and m.warning == self.model.warning:
            return
        self.use_model(m)
        print(f"[gw] *** new model from {self.a.model_topic}: {m.name}, "
              f"warning {m.warning:.4f}, abnormal {m.abnormal:.4f} ***")
        if self.node_born:
            self.rebirth_all()   # births carry the new model name and alarm levels


    # ---------- topics ----------
    def t(self, mtype, device=None):
        return f"{self.base}/{mtype}/{self.a.node}" + (f"/{device}" if device else "")

    # ---------- NDEATH (Will) and NBIRTH share one bdSeq ----------
    def arm_death(self):
        self.bd_seq = spb.getBdSeqNum()            # Tahu counter, 0..255
        self.state_file.parent.mkdir(exist_ok=True)
        self.state_file.write_text(str(spb.bdSeq))
        death = Payload()
        addm(death, "bdSeq", None, DT.Int64, self.bd_seq, now_ms())
        self.c.will_set(self.t("NDEATH"), death.SerializeToString(), qos=1, retain=False)

    def publish_nbirth(self):
        ts = now_ms()
        p = spb.getNodeBirthPayload()             # resets seq to 0
        p.ClearField("metrics")
        addm(p, "bdSeq", None, DT.Int64, self.bd_seq, ts)
        addm(p, "Node Control/Rebirth", *NODE_METRICS["Node Control/Rebirth"], False, ts)
        addm(p, "Node Info/Machines", *NODE_METRICS["Node Info/Machines"],
             sum(d["born"] or d["online"] for d in self.devices.values()), ts)
        addm(p, "Node Info/Version", *NODE_METRICS["Node Info/Version"], VERSION, ts)
        self.pub(self.t("NBIRTH"), p)
        self.node_born = True
        print(f"[gw] NBIRTH bdSeq={self.bd_seq} seq={p.seq}")

    def publish_dbirth(self, m, fs=4000):
        ts = now_ms()
        p = spb.getDeviceBirthPayload()
        for name, (alias, dt) in self.metrics_for(m).items():
            spb.addNullMetric(p, name, alias, dt)
            p.metrics[-1].timestamp = ts
        if self.devices[m].get("kind") == "engine":
            props = {"Properties/Kind": "engine", "Properties/Unit": "cycles",
                     "Properties/Sensor": "C MAPSS replay (21 sensors)"}
            if self.rul:
                props.update({"Properties/Model": self.rul.name, "Properties/WarningThr": float(self.rul.warning),
                              "Properties/AbnormalThr": float(self.rul.abnormal)})
        else:
            props = {"Properties/Kind": "bearing", "Properties/SampleRateHz": int(fs), "Properties/Unit": "g",
                     "Properties/Sensor": "ADXL355 (simulated)"}
            if self.model:
                props.update({"Properties/Model": self.model.name,
                              "Properties/WarningThr": self.model.warning,
                              "Properties/AbnormalThr": self.model.abnormal})
        for name, v in props.items():
            addm(p, name, *DEVICE_PROPS[name], v, ts)
        maint = bool(self.devices[m].get("maint"))
        for name, (alias, dt) in CONTROL_METRICS.items():
            addm(p, name, alias, dt, maint if name.endswith("Maintenance") else False, ts)
        self.pub(self.t("DBIRTH", m), p)
        self.devices[m]["born"] = True
        print(f"[gw] DBIRTH {m} seq={p.seq}")

    def publish_ddeath(self, m):
        p = spb.getDdataPayload()
        self.pub(self.t("DDEATH", m), p)
        self.devices[m]["born"] = False
        self.mmas.reset(m)
        if self.rul_tracker:
            self.rul_tracker.reset(m)
        print(f"[gw] DDEATH {m} seq={p.seq}")

    def rebirth_all(self):
        self.publish_nbirth()
        for m, d in self.devices.items():
            d["born"] = False
            if d["online"]:
                self.publish_dbirth(m, d["fs"])

    def pub(self, topic, payload, qos=0):
        body = payload.SerializeToString()
        self.c.publish(topic, body, qos=qos, retain=False)
        return len(body)

    # ---------- MQTT callbacks ----------
    def on_connect(self, c, userdata, flags, rc, props):
        if rc.is_failure:
            print(f"[gw] connect refused: {rc}")
            return
        print(f"[gw] connected to {self.a.host}:{self.port}{' (TLS)' if self.port == 8883 else ''} as edge node {self.a.group}/{self.a.node}")
        c.subscribe([(self.t("NCMD"), 1), (f"{self.base}/DCMD/{self.a.node}/+", 1),
                     (f"co326/{self.a.site}/+/vibration", 1 if self.a.persistent_session else 0),
                     (f"co326/{self.a.site}/+/cycle", 1 if self.a.persistent_session else 0),
                     (f"co326/{self.a.site}/+/status", 1)]
                    + ([(self.a.model_topic, 1)] if self.a.model_topic else []))
        with self.lock:
            self.rebirth_all()

    def on_disconnect(self, c, userdata, flags, rc, props):
        print(f"[gw] disconnected: {rc}")
        with self.lock:
            self.node_born = False
            for d in self.devices.values():
                d["born"] = False
            if not self.stopping:
                self.arm_death()   # new session gets a new bdSeq (used by the auto reconnect)

    def on_message(self, c, userdata, msg):
        parts = msg.topic.split("/")
        with self.lock:
            try:
                if msg.topic == self.a.model_topic:
                    self.load_model_message(msg.payload)
                elif parts[0] == "spBv1.0":
                    self.handle_command(parts, msg.payload)
                elif parts[-1] == "status":
                    self.handle_status(parts[2], json.loads(msg.payload))
                elif parts[-1] == "vibration":
                    self.handle_window(parts[2], json.loads(msg.payload))
                elif parts[-1] == "cycle":
                    self.handle_cycle(parts[2], json.loads(msg.payload))
            except Exception as e:  # keep the gateway alive on a bad message
                print(f"[gw] error on {msg.topic}: {e!r}")

    def dev(self, m):
        return self.devices.setdefault(m, {"born": False, "online": False, "last_seq": None,
                                           "missed": 0, "fs": 4000, "status": None, "maint": False,
                                           "kind": None})

    def handle_status(self, m, s):
        d = self.dev(m)
        d["online"] = s.get("state") == "online"
        if not d["online"] and d["born"] and self.node_born:
            self.publish_ddeath(m)

    def handle_window(self, m, w):
        t_rx = now_ms()
        d = self.dev(m)
        d["online"], d["fs"] = True, w.get("fs", 4000)
        if d["kind"] != "bearing":
            if d["born"] and self.node_born:
                self.publish_ddeath(m)   # same name was an engine before: new birth with the right metrics
            d["kind"] = "bearing"
        if not self.node_born:
            return
        if not d["born"]:
            self.publish_dbirth(m, d["fs"])

        x = np.frombuffer(base64.b64decode(w["data"]), dtype="<f4")
        if d["last_seq"] is not None and w["seq"] > d["last_seq"] + 1:
            d["missed"] += w["seq"] - d["last_seq"] - 1
        d["last_seq"] = w["seq"]

        cond = w.get("condition", self.a.condition)
        t0 = time.perf_counter()
        values = window_stats(x)
        health = ""
        if self.model:
            feats = self.model.features(x, cond)
            values.update({f"Features/{c}": feats[c] for c in self.model.cols})
            score = self.model.score(feats, cond)
            if score is None:
                if cond not in self.warned:
                    print(f"[gw] model has no normalization for condition {cond}, health metrics are null")
                    self.warned.add(cond)
                values.update({k: None for k in HEALTH_METRICS})
            else:
                mm = self.mmas.update((m, cond), score)
                learning = self.learn_step(m, cond, mm)
                warn, abn = self.levels(m, cond)
                st = 3 if d["maint"] else 2 if mm >= abn else 1 if mm >= warn else 0
                values.update({"Health/Score": score, "Health/MMAS": mm, "Health/Status": st,
                               "Health/WarningLevel": warn, "Health/Learning": learning})
                health = (f" score={score:.4f} mmas={mm:.4f} {STATUS_TEXT.get(st, 'maintenance')}"
                          + (" learning" if learning else "")
                          + (" (own level)" if cond in self.baselines.get(m, {}) else ""))
                if st != d["status"]:
                    if d["status"] is not None:
                        print(f"[gw] *** {m} status {STATUS_TEXT.get(d['status'], 'maintenance')} -> "
                              f"{STATUS_TEXT.get(st, 'maintenance')} ***")
                    d["status"] = st
        values["Device Control/Maintenance"] = bool(d["maint"])
        values.update({"Window/Seq": int(w["seq"]), "Window/Samples": int(x.size),
                       "Window/Missed": int(d["missed"]), "Link/DelayMs": float(t_rx - w["ts"]),
                       "Machine/Condition": cond,
                       "Edge/ProcessMs": (time.perf_counter() - t0) * 1000})

        p = spb.getDdataPayload()
        ts = int(w["ts"])  # measurement time = when the machine took the window
        # Data that arrives late (from a buffer after an outage) is marked historical,
        # as Sparkplug asks, so hosts store it with its own time and do not treat it as live.
        historical = (t_rx - ts) > self.a.historical_ms
        if historical:
            self.stats["historical"] = self.stats.get("historical", 0) + 1
        for name, v in values.items():
            alias, dt = self.metrics[name] if name in self.metrics else CONTROL_METRICS[name]
            if v is None:
                spb.addNullMetric(p, None, alias, dt)
                p.metrics[-1].timestamp = ts
            else:
                addm(p, None, alias, dt, v, ts)   # alias only, no name
            if historical:
                p.metrics[-1].is_historical = True
        n = self.pub(self.t("DDATA", m), p, qos=1 if self.a.persistent_session else 0)
        self.stats["ddata"] += 1
        self.stats["bytes"] += n
        print(f"[gw] DDATA {m} seq={p.seq} win={w['seq']} rms={values['Vibration/RMS']:.4f}"
              f"{health} {n} B {values['Edge/ProcessMs']:.1f} ms" + (" historical" if historical else ""))

    def learn_step(self, m, cond, mm):
        """Collects MMAS values while 'Learn Baseline' runs. Returns True while learning."""
        lm = self.learning.get(m)
        if lm is None:
            return False
        vals = lm.setdefault(cond, [])
        vals.append(mm)
        if len(vals) < self.a.baseline_windows:
            return True
        level = self.a.baseline_factor * max(vals)
        self.baselines.setdefault(m, {})[cond] = level
        del lm[cond]
        if not lm:
            del self.learning[m]
        self.save_baselines()
        print(f"[gw] *** {m} {cond}: learned warning level {level:.4f} "
              f"(global {self.model.warning:.4f}, policy {self.a.baseline_policy}) ***")
        return False

    def handle_cycle(self, m, c):
        t_rx = now_ms()
        d = self.dev(m)
        d["online"] = True
        if d["kind"] != "engine":
            if d["born"] and self.node_born:
                self.publish_ddeath(m)
            d["kind"] = "engine"
        if not self.node_born:
            return
        if not d["born"]:
            self.publish_dbirth(m)
        t0 = time.perf_counter()
        values = {"Engine/Cycle": int(c["cycle"]), "Engine/Condition": int(c["cond"])}
        rul = self.rul_tracker.update(m, c["sensors"], c["cond"]) if self.rul_tracker else None
        if rul is None:
            values.update({"Health/RUL": None, "Health/Status": None})
        else:
            st = 3 if d["maint"] else self.rul.status(rul)
            values.update({"Health/RUL": rul, "Health/Status": st})
            if st != d["status"]:
                if d["status"] is not None:
                    print(f"[gw] *** {m} status {STATUS_TEXT.get(d['status'], 'maintenance')} -> "
                          f"{STATUS_TEXT.get(st, 'maintenance')} (RUL {rul:.0f}) ***")
                d["status"] = st
        truth = c.get("sim_truth", {}).get("true_rul")
        values["Sim/TrueRUL"] = float(truth) if truth is not None else None
        values["Link/DelayMs"] = float(t_rx - c["ts"])
        values["Edge/ProcessMs"] = (time.perf_counter() - t0) * 1000
        values["Device Control/Maintenance"] = bool(d["maint"])

        p = spb.getDdataPayload()
        ts = int(c["ts"])
        historical = (t_rx - ts) > self.a.historical_ms
        for name, v in values.items():
            alias, dt = self.engine_metrics[name] if name in self.engine_metrics else CONTROL_METRICS[name]
            if v is None:
                spb.addNullMetric(p, None, alias, dt)
                p.metrics[-1].timestamp = ts
            else:
                addm(p, None, alias, dt, v, ts)
            if historical:
                p.metrics[-1].is_historical = True
        n = self.pub(self.t("DDATA", m), p, qos=1 if self.a.persistent_session else 0)
        self.stats["ddata"] += 1
        self.stats["bytes"] += n
        rul_txt = "RUL -" if rul is None else f"RUL {rul:.1f} {STATUS_TEXT.get(values['Health/Status'], 'maintenance')}"
        print(f"[gw] DDATA {m} seq={p.seq} cycle={c['cycle']} {rul_txt}"
              + (f" (true {truth:.0f})" if truth is not None else "") + f" {n} B")

    def handle_command(self, parts, body):
        p = Payload.FromString(body)
        mtype = parts[2]
        if mtype == "NCMD":
            names = {a: n for n, (a, _) in NODE_METRICS.items()}
            for mt in p.metrics:
                if (mt.name or names.get(mt.alias)) == "Node Control/Rebirth" and mt.boolean_value:
                    print("[gw] NCMD rebirth requested")
                    self.rebirth_all()
            return
        m = parts[4]
        if m not in self.devices:
            print(f"[gw] DCMD for unknown machine {m}, ignored")
            return
        d = self.devices[m]
        names = {a: n for n, (a, _) in CONTROL_METRICS.items()}
        for mt in p.metrics:
            name = mt.name or names.get(mt.alias, "")
            v = mt.boolean_value
            if name == "Device Control/Reset MMAS" and v:
                self.mmas.reset(m)
                if self.rul_tracker:
                    self.rul_tracker.reset(m)
                d["status"] = None
                print(f"[gw] DCMD {m}: MMAS history cleared")
            elif name == "Device Control/Learn Baseline" and v:
                if d.get("kind") == "engine" or not self.model:
                    print(f"[gw] DCMD {m}: learn baseline is for bearings with a model, ignored")
                    continue
                self.mmas.reset(m)          # start fresh: the machine was just serviced
                self.learning[m] = {}
                self.baselines.pop(m, None)
                d["status"] = None
                print(f"[gw] *** DCMD {m}: learning its healthy level from the next "
                      f"{self.a.baseline_windows} windows ***")
            elif name == "Device Control/Clear Baseline" and v:
                self.baselines.pop(m, None)
                self.learning.pop(m, None)
                self.save_baselines()
                d["status"] = None
                print(f"[gw] DCMD {m}: learned level cleared, global level again")
            elif name == "Device Control/Rebirth" and v:
                if self.node_born and d["online"]:
                    self.publish_dbirth(m, d["fs"])
                print(f"[gw] DCMD {m}: rebirth")
            elif name == "Device Control/Maintenance":
                d["maint"] = bool(v)
                d["status"] = None
                print(f"[gw] *** DCMD {m}: maintenance {'ON, alarms held' if v else 'OFF'} ***")
            else:
                print(f"[gw] DCMD {m}: unknown metric {name or mt.alias}, ignored")

    # ---------- run ----------
    def run(self):
        try:
            self.port = mqtt_security.setup(self.c, self.a.node, self.a.port)
            self.c.connect(self.a.host, self.port, keepalive=self.a.keepalive)
        except OSError as e:
            raise SystemExit(f"[gw] cannot reach broker at {self.a.host}:{self.a.port} ({e}). Is Mosquitto running?")
        try:
            self.c.loop_forever(retry_first_connection=False)
        except KeyboardInterrupt:
            print("\n[gw] stopping")
            self.stopping = True
        finally:
            with self.lock:
                # Clean stop: send NDEATH ourselves, with the same bdSeq as the NBIRTH.
                p = Payload()
                addm(p, "bdSeq", None, DT.Int64, self.bd_seq, now_ms())
                info = self.c.publish(self.t("NDEATH"), p.SerializeToString(), qos=1)
            try:
                self.c.loop_start()
                info.wait_for_publish(timeout=2)
            except Exception:
                pass
            self.c.disconnect()
            self.c.loop_stop()
            if self.stats["ddata"]:
                print(f"[gw] sent {self.stats['ddata']} DDATA, mean {self.stats['bytes'] / self.stats['ddata']:.0f} B each")


def addm(container, name, alias, dt, value, ts):
    """Tahu addMetric with an explicit timestamp (its default is fixed at import time)."""
    return spb.addMetric(container, name, alias, dt, value, ts)


def main():
    ap = argparse.ArgumentParser(description="CO326 Sparkplug B edge gateway")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--group", default="co326")
    ap.add_argument("--node", default="gateway1")
    ap.add_argument("--site", default="plant1", help="site of the machine topics co326/<site>/...")
    ap.add_argument("--keepalive", type=int, default=10)
    ap.add_argument("--model", default="models/ae_deploy.json", help="model JSON from export_model.py")
    ap.add_argument("--no-model", action="store_true", help="send stats only")
    ap.add_argument("--condition", default="N15_M07_F10", help="used if a window has no condition")
    ap.add_argument("--no-persistent-session", dest="persistent_session", action="store_false",
                    help="store and forward off: windows sent while the gateway is offline are lost")
    ap.add_argument("--historical-ms", type=int, default=5000,
                    help="windows older than this when they arrive are sent as historical")
    ap.add_argument("--rul-model", default="models/rul_deploy.json",
                    help="RUL model JSON from edge_rul.py --export ('' = off)")
    ap.add_argument("--baseline-windows", type=int, default=50,
                    help="windows per condition used by 'Learn Baseline'")
    ap.add_argument("--baseline-factor", type=float, default=1.2,
                    help="learned warning = factor x max MMAS of the baseline windows")
    ap.add_argument("--baseline-policy", choices=["raise", "learned"], default="raise",
                    help="raise: level = max(global, learned), only removes false alarms; learned: learned only")
    ap.add_argument("--model-topic", default="co326/fl/model/latest",
                    help="MQTT topic for new models ('' = off)")
    Gateway(ap.parse_args()).run()


if __name__ == "__main__":
    main()

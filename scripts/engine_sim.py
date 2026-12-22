"""
Engine simulator (Level 3): replays one NASA C MAPSS test engine, one cycle per message.

Publishes co326/<site>/<engine>/cycle with the 3 settings and 21 sensors of each cycle,
and co326/<site>/<engine>/status (retained, Last Will), like machine_sim.py.
Test engines stop before failure; the true RUL at each cycle is
(true RUL at the last cycle) + (last cycle - this cycle). It is sent as sim_truth only,
for the dashboard to compare; the gateway does not use it.

  python scripts/engine_sim.py --engine E1 --fd FD001 --unit 24
  python scripts/engine_sim.py --engine E2 --fd FD004 --unit 10 --rate 4
  python scripts/engine_sim.py --list FD001          (test engines with the lowest true RUL)
"""
import argparse
import json
import threading
import time
from pathlib import Path

import pandas as pd
import paho.mqtt.client as mqtt

import mqtt_security

DATA = Path("data/processed/cmapss_test.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="E1")
    ap.add_argument("--fd", default="FD001")
    ap.add_argument("--unit", type=int, default=24)
    ap.add_argument("--rate", type=float, default=2.0, help="cycles per second")
    ap.add_argument("--site", default="plant1")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--list", metavar="FD", help="show test engines of this subset, lowest true RUL first")
    a = ap.parse_args()

    df = pd.read_csv(DATA)
    if a.list:
        last = df[(df.fd == a.list) & df.true_rul.notna()].sort_values("true_rul")
        print(last[["unit", "cycle", "true_rul"]].head(15).to_string(index=False))
        return
    eng = df[(df.fd == a.fd) & (df.unit == a.unit)].sort_values("cycle")
    if eng.empty:
        raise SystemExit(f"No test engine {a.unit} in {a.fd}")
    last_cycle, rul_end = int(eng.cycle.max()), float(eng.true_rul.dropna().iloc[0])

    base = f"co326/{a.site}/{a.engine}"
    connected = threading.Event()
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"sim-{a.site}-{a.engine}")
    status = lambda s: json.dumps({"state": s, "machine": a.engine, "ts": int(time.time() * 1000)})
    c.will_set(f"{base}/status", status("offline"), qos=1, retain=True)
    c.on_connect = lambda cl, u, f, rc, p: (cl.publish(f"{base}/status", status("online"), qos=1, retain=True),
                                           connected.set())
    c.reconnect_delay_set(1, 2)
    port = mqtt_security.setup(c, "machines", a.port)
    c.connect(a.host, port, keepalive=30)
    c.loop_start()
    if not connected.wait(10):
        raise SystemExit("no connection to the broker")
    print(f"[engine] {a.engine} = {a.fd} test unit {a.unit}: {len(eng)} cycles, "
          f"true RUL at the end {rul_end:.0f}")

    sensors = [f"x{i}" for i in range(1, 22)]
    period, next_t = 1.0 / a.rate, time.monotonic()
    try:
        for r in eng.itertuples(index=False):
            true_rul = rul_end + last_cycle - r.cycle
            msg = {"ts": int(time.time() * 1000), "cycle": int(r.cycle), "cond": int(r.cond),
                   "settings": [r.s1, r.s2, r.s3], "sensors": {s: getattr(r, s) for s in sensors},
                   "sim_truth": {"fd": a.fd, "unit": a.unit, "true_rul": true_rul}}
            c.publish(f"{base}/cycle", json.dumps(msg), qos=1)
            print(f"[engine] {a.engine} cycle {int(r.cycle)} true RUL {true_rul:.0f}")
            next_t += period
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        pass
    finally:
        c.publish(f"{base}/status", status("offline"), qos=1, retain=True).wait_for_publish(2)
        c.disconnect()
        c.loop_stop()


if __name__ == "__main__":
    main()

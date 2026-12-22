"""
Reliability tests (Phase 7, Evaluation goal 4): broker down and gateway offline,
with store and forward ON and OFF.

For each run:
  * a test monitor (persistent MQTT session) records every DDATA, NBIRTH and NDEATH,
  * the gateway and the machines start (replay data, 1 window per second),
  * after --fault-at seconds the fault starts and lasts --fault-len seconds:
      broker   : the broker is stopped (docker compose stop mosquitto), then started again
      gateway  : the gateway process is killed, then started again
  * the machines stop after --duration windows; the test waits for the data to drain.

Measured per machine: windows sent, windows that reached the plant (unique Window/Seq in DDATA),
windows lost, windows sent late as historical, the largest delay, and for the gateway fault
the time until the plant saw NDEATH. Store and forward ON = machine buffer (QoS 1) + gateway
persistent session; OFF = machines drop windows while offline, gateway uses a clean session.

  python scripts/reliability_tests.py                       (both faults, buffer on and off: 4 runs, ~8 min)
  python scripts/reliability_tests.py --faults gateway --buffer on

Output: results/reliability_tests.csv and a table on screen. Logs: results/reliability/<run>/
"""
import argparse
import csv
import subprocess
import sys
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tahu"))
sys.path.insert(0, str(HERE))
from sparkplug_b_pb2 import Payload  # noqa: E402
import mqtt_security                  # noqa: E402

WINDOW_SEQ_ALIAS = 14                 # Window/Seq in spb_gateway.py
OUT = Path("results/reliability_tests.csv")


class Recorder:
    """Persistent-session monitor: keeps DDATA it would miss during a broker restart."""

    def __init__(self, host, port_in, tag):
        self.lock = threading.Lock()
        self.seen = {}        # machine -> {window seq: (rx time, window ts, historical)}
        self.events = []      # (time, type, edge)
        self.c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"reltest-{tag}", clean_session=False)
        self.c.reconnect_delay_set(1, 2)
        self.c.on_connect = lambda c, u, f, rc, p: c.subscribe("spBv1.0/co326/#", qos=1)
        self.c.on_message = self.on_message
        port = mqtt_security.setup(self.c, "monitor", port_in)
        self.c.connect(host, port, keepalive=10)
        self.c.loop_start()

    def on_message(self, c, u, msg):
        parts = msg.topic.split("/")
        t = time.time()
        mtype = parts[2]
        if mtype in ("NBIRTH", "NDEATH", "DBIRTH", "DDEATH"):
            with self.lock:
                self.events.append((t, mtype, parts[3] + ("/" + parts[4] if len(parts) > 4 else "")))
            return
        if mtype != "DDATA":
            return
        p = Payload.FromString(msg.payload)
        for m in p.metrics:
            if m.alias == WINDOW_SEQ_ALIAS or m.name == "Window/Seq":
                with self.lock:
                    self.seen.setdefault(parts[4], {}).setdefault(
                        int(m.long_value), (t, m.timestamp / 1000, m.is_historical))
                break

    def close(self):
        self.c.loop_stop()
        self.c.disconnect()


def broker(action, a):
    if a.broker == "docker":
        subprocess.run(["docker", "compose", action, "mosquitto"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:   # local broker, for testing this script without Docker
        if action == "stop":
            subprocess.run(["pkill", "-TERM", "-x", "mosquitto"])
            time.sleep(1)
        else:
            subprocess.Popen(["mosquitto", "-c", a.local_conf], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_broker(host, port, limit=30):
    import socket
    end = time.time() + limit
    while time.time() < end:
        try:
            socket.create_connection((host, port), timeout=1).close()
            return True
        except OSError:
            time.sleep(0.5)
    return False


def run_one(fault, buffer_on, a):
    tag = f"{fault}_buffer_{'on' if buffer_on else 'off'}"
    logdir = Path("results/reliability") / tag
    logdir.mkdir(parents=True, exist_ok=True)
    py = [sys.executable, "-u"]
    port = 8883 if mqtt_security.enabled() else 1883
    print(f"\n=== {tag}: fault at {a.fault_at} s for {a.fault_len} s, {a.duration} windows per machine ===")

    rec = Recorder(a.host, 1883, f"{tag}-{int(time.time())}")
    gw_args = [str(HERE / "spb_gateway.py")] + ([] if buffer_on else ["--no-persistent-session"])
    files = []

    def start(name, args):
        f = open(logdir / f"{name}.log", "a")
        files.append(f)
        return subprocess.Popen(py + args, stdout=f, stderr=subprocess.STDOUT)

    gw = start("gateway", gw_args)
    time.sleep(3)
    machines = []
    for spec in a.machines:
        name, path = spec.split("=", 1)
        machines.append(start(name, [str(HERE / "machine_sim.py"), "--machine", name, "--replay", path,
                                     "--count", str(a.duration), "--buffer", str(600 if buffer_on else 0)]))
    t0 = time.time()
    time.sleep(a.fault_at)
    t_fault = time.time()
    if fault == "broker":
        print("    stopping the broker ...", flush=True)
        broker("stop", a)
    else:
        print("    killing the gateway ...", flush=True)
        gw.kill()
        gw.wait()
    time.sleep(a.fault_len)
    t_restore = time.time()
    if fault == "broker":
        print("    starting the broker again ...", flush=True)
        broker("start", a)
        wait_broker(a.host, port)
    else:
        print("    starting the gateway again ...", flush=True)
        gw = start("gateway", gw_args)

    for p in machines:
        p.wait(timeout=a.duration + a.fault_len + 120)
    time.sleep(a.drain)
    gw.terminate()
    try:
        gw.wait(10)
    except subprocess.TimeoutExpired:
        gw.kill()
    rec.close()
    for f in files:
        f.close()

    rows = []
    with rec.lock:
        ndeath = [t for t, typ, _ in rec.events if typ == "NDEATH" and t >= t_fault]
        for spec in a.machines:
            name = spec.split("=", 1)[0]
            got = rec.seen.get(name, {})
            hist = [v for v in got.values() if v[2]]
            after = [v[0] for v in got.values() if v[0] >= t_restore]
            rows.append({
                "fault": fault, "store_and_forward": "on" if buffer_on else "off", "machine": name,
                "windows_sent": a.duration,
                "windows_received": len(got),
                "windows_lost": a.duration - len(got),
                "lost_during_fault_pct": round(100 * (a.duration - len(got)) / max(1, a.fault_len), 1),
                "historical": len(hist),
                "max_delay_s": round(max((rx - ts for rx, ts, _ in got.values()), default=0), 1),
                "ndeath_after_s": round(ndeath[0] - t_fault, 1) if ndeath and fault == "gateway" else "",
                "first_data_after_restore_s": round(min(after) - t_restore, 1) if after else "",
                "run_s": round(time.time() - t0),
            })
    for r in rows:
        print(f"    {r['machine']}: received {r['windows_received']}/{r['windows_sent']}, lost {r['windows_lost']}, "
              f"historical {r['historical']}, max delay {r['max_delay_s']} s"
              + (f", NDEATH after {r['ndeath_after_s']} s" if r['ndeath_after_s'] != "" else ""))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--faults", nargs="+", choices=["broker", "gateway"], default=["broker", "gateway"])
    ap.add_argument("--buffer", choices=["on", "off", "both"], default="both")
    ap.add_argument("--machines", nargs="+",
                    default=["M1=data/replay/K001_N15_M07_F10.npz", "M2=data/replay/KA04_N15_M07_F10.npz"])
    ap.add_argument("--duration", type=int, default=90, help="windows per machine (1 per second)")
    ap.add_argument("--fault-at", type=float, default=30)
    ap.add_argument("--fault-len", type=float, default=30)
    ap.add_argument("--drain", type=float, default=10, help="seconds to wait for late data at the end")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--broker", choices=["docker", "local"], default="docker")
    ap.add_argument("--local-conf", default="", help="mosquitto config for --broker local")
    a = ap.parse_args()

    for spec in a.machines:
        if not Path(spec.split("=", 1)[1]).exists():
            sys.exit(f"Replay file missing: {spec}. Make it with scripts/export_replay.py")
    buffers = {"on": [True], "off": [False], "both": [False, True]}[a.buffer]
    rows = []
    for fault in a.faults:
        for b in buffers:
            rows += run_one(fault, b, a)
            OUT.parent.mkdir(exist_ok=True)
            with OUT.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    print(f"\n=== Summary ({a.fault_len:.0f} s fault, {len(a.machines)} machines, {a.duration} windows each) ===")
    print(f"{'fault':8s} {'store&fwd':9s} {'lost':>5s} {'historical':>10s} {'max delay':>9s} {'NDEATH':>7s}")
    for fault in a.faults:
        for b in buffers:
            rs = [r for r in rows if r["fault"] == fault and r["store_and_forward"] == ("on" if b else "off")]
            lost = sum(r["windows_lost"] for r in rs)
            sent = sum(r["windows_sent"] for r in rs)
            nd = rs[0]["ndeath_after_s"]
            print(f"{fault:8s} {'on' if b else 'off':9s} {lost:>3d}/{sent:<3d} {sum(r['historical'] for r in rs):>8d} "
                  f"{max(r['max_delay_s'] for r in rs):>8.1f}s {str(nd) + ' s' if nd != '' else '-':>7s}")
    print(f"\nResults: {OUT}")


if __name__ == "__main__":
    main()

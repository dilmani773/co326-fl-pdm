"""
Send one Sparkplug B DCMD to a machine (same message the dashboard buttons send).

  python scripts/send_dcmd.py M1 "Learn Baseline"
  python scripts/send_dcmd.py M1 "Clear Baseline"
  python scripts/send_dcmd.py M1 Maintenance false
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tahu"))
import sparkplug_b as spb                      # noqa: E402
from sparkplug_b import MetricDataType as DT   # noqa: E402
import mqtt_security                           # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("machine")
    ap.add_argument("command", help='e.g. "Learn Baseline", "Clear Baseline", "Reset MMAS", Rebirth, Maintenance')
    ap.add_argument("value", nargs="?", default="true", choices=["true", "false"])
    ap.add_argument("--group", default="co326")
    ap.add_argument("--node", default="gateway1")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    a = ap.parse_args()

    p = spb.getDdataPayload()
    spb.addMetric(p, f"Device Control/{a.command}", None, DT.Boolean, a.value == "true", int(time.time() * 1000))
    done = threading.Event()
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"dcmd-{time.time_ns()}")
    c.on_connect = lambda *x: done.set()
    port = mqtt_security.setup(c, "nodered", a.port)   # the dashboard's identity may send DCMD
    c.connect(a.host, port)
    c.loop_start()
    done.wait(5)
    topic = f"spBv1.0/{a.group}/DCMD/{a.node}/{a.machine}"
    c.publish(topic, p.SerializeToString(), qos=1).wait_for_publish(5)
    print(f"sent {a.command} = {a.value} to {topic}")
    c.disconnect()
    c.loop_stop()


if __name__ == "__main__":
    main()

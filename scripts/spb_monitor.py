"""
Sparkplug B monitor for the CO326 FL PdM project (Phase 5, step 2).
Acts like a small host application: decodes every spBv1.0 message,
maps aliases back to names from the BIRTH messages, and checks that
the seq number (0..255, per edge node) has no gaps.

  python scripts/spb_monitor.py
  python scripts/spb_monitor.py --rebirth          # ask gateway1 to resend births first
  python scripts/spb_monitor.py --only DDATA,DBIRTH

If it sees DDATA with an alias it does not know (it started after the
births), it sends an NCMD rebirth, as the Sparkplug spec asks.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import paho.mqtt.client as mqtt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tahu"))
from sparkplug_b import MetricDataType as DT, addMetric  # noqa: E402
from sparkplug_b_pb2 import Payload                     # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mqtt_security                                    # noqa: E402


def value_of(m):
    if m.is_null:
        return None
    field = m.WhichOneof("value")
    v = getattr(m, field) if field else None
    if isinstance(v, float):
        return round(v, 4)
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--group", default="co326")
    ap.add_argument("--rebirth", action="store_true", help="send NCMD rebirth to every node seen")
    ap.add_argument("--only", default="", help="comma list of types to print, e.g. DDATA,DBIRTH")
    args = ap.parse_args()
    only = set(filter(None, args.only.upper().split(",")))

    aliases = {}      # (node, device or "") -> {alias: name}
    last_seq = {}     # node -> last seq
    asked = {}        # node -> time of last rebirth request
    counts = {"msgs": 0, "gaps": 0}

    def ask_rebirth(c, node, why):
        if time.time() - asked.get(node, 0) < 5:
            return
        asked[node] = time.time()
        p = Payload()
        p.timestamp = int(time.time() * 1000)
        addMetric(p, "Node Control/Rebirth", None, DT.Boolean, True, p.timestamp)
        c.publish(f"spBv1.0/{args.group}/NCMD/{node}", p.SerializeToString(), qos=1)
        print(f"[mon] -> NCMD rebirth to {node} ({why})")

    def on_connect(c, userdata, flags, rc, props):
        print(f"[mon] connected ({rc}), subscribing to spBv1.0/{args.group}/#")
        c.subscribe(f"spBv1.0/{args.group}/#", qos=1)

    def on_message(c, userdata, msg):
        parts = msg.topic.split("/")
        if len(parts) < 4:
            return
        mtype, node = parts[2], parts[3]
        dev = parts[4] if len(parts) > 4 else ""
        if mtype in ("NCMD", "DCMD"):
            return
        p = Payload.FromString(msg.payload)
        counts["msgs"] += 1

        # seq check (NDEATH has no seq; NBIRTH restarts at 0)
        note = ""
        if mtype == "NBIRTH":
            last_seq[node] = p.seq
        elif mtype != "NDEATH" and node in last_seq:
            want = (last_seq[node] + 1) % 256
            if p.seq != want:
                counts["gaps"] += 1
                note = f"  SEQ GAP: expected {want}"
            last_seq[node] = p.seq
        if mtype == "NDEATH":
            last_seq.pop(node, None)

        key = (node, dev)
        if mtype in ("NBIRTH", "DBIRTH"):
            aliases[key] = {m.alias: m.name for m in p.metrics if m.HasField("alias")}

        names, unknown = [], False
        for m in p.metrics:
            name = m.name or aliases.get(key, {}).get(m.alias)
            if name is None:
                unknown = True
                name = f"alias{m.alias}"
            names.append(f"{name}={value_of(m)}")
        if unknown:
            ask_rebirth(c, node, "unknown alias")
        if args.rebirth and mtype in ("DDATA", "NBIRTH", "DBIRTH") and node not in asked:
            ask_rebirth(c, node, "--rebirth")

        if only and mtype not in only:
            return
        who = f"{node}/{dev}" if dev else node
        seq = "-" if mtype == "NDEATH" else p.seq
        print(f"[mon] {mtype:6} {who:16} seq={seq:<3} {len(msg.payload):4d} B  " + ", ".join(names) + note)

    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"spb-monitor-{os.getpid()}")
    c.on_connect = on_connect
    c.on_message = on_message
    c.connect(args.host, mqtt_security.setup(c, "monitor", args.port), keepalive=30)
    try:
        c.loop_forever()
    except KeyboardInterrupt:
        print(f"\n[mon] {counts['msgs']} messages, {counts['gaps']} seq gaps")
        c.disconnect()


if __name__ == "__main__":
    main()

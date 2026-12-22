"""
Test subscriber for the CO326 machine simulator.
Decodes each vibration window, checks its size, recomputes RMS,
and prints the one way delay (publish time to receive time).

  python scripts/check_sub.py
  python scripts/check_sub.py --topic "co326/plant1/M2/#"
"""
import argparse
import base64
import json
import time

import numpy as np
import paho.mqtt.client as mqtt

import mqtt_security


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--topic", default="co326/#")
    args = ap.parse_args()

    last_seq = {}

    def on_connect(c, userdata, flags, reason_code, properties):
        print(f"[sub] connected ({reason_code}), subscribing to {args.topic}")
        c.subscribe(args.topic, qos=1)

    def on_message(c, userdata, msg):
        if msg.topic.endswith("/status"):
            print(f"[sub] {msg.topic} retained={msg.retain} {msg.payload.decode()}")
            return
        if not msg.topic.endswith("/vibration"):
            print(f"[sub] {msg.topic} {msg.payload[:80]!r}")
            return
        p = json.loads(msg.payload)
        x = np.frombuffer(base64.b64decode(p["data"]), dtype="<f4")
        rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        delay_ms = time.time() * 1000 - p["ts"]
        gap = ""
        prev = last_seq.get(msg.topic)
        if prev is not None and p["seq"] != prev + 1:
            gap = f"  GAP: missed {p['seq'] - prev - 1}"
        last_seq[msg.topic] = p["seq"]
        ok = "ok" if x.size == p["n"] and abs(rms - p["stats"]["rms"]) < 1e-4 else "MISMATCH"
        print(f"[sub] {msg.topic} seq={p['seq']} n={x.size} rms={rms:.4f} "
              f"kurt={p['stats']['kurtosis']:.2f} delay={delay_ms:.1f} ms {ok}{gap}")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="check-sub")
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(args.host, mqtt_security.setup(client, "monitor", args.port), keepalive=30)
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        client.disconnect()


if __name__ == "__main__":
    main()

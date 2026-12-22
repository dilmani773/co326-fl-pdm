"""
Machine simulator for the CO326 FL PdM project (Phase 5, step 1).

Publishes one 1 s vibration window per message over plain MQTT,
matching the project data format: 4 kHz, 4000 samples, unit g (ADXL355 like).

Signal sources
  synthetic  healthy / outer / inner / degrade (outer fault that grows)
  replay     real windows from a .npy file of shape (n_windows, 4000)

Topics (plain MQTT for now, Sparkplug B comes next)
  co326/<site>/<machine>/vibration   window + quick stats
  co326/<site>/<machine>/status      retained "online" / "offline" (LWT)

Examples (PowerShell)
  python scripts/machine_sim.py --machine M1 --mode healthy
  python scripts/machine_sim.py --machine M2 --mode outer --severity 0.6
  python scripts/machine_sim.py --machine M3 --mode degrade --ramp 120
  python scripts/machine_sim.py --machine M4 --replay data/replay/KA04_N15_M07_F10.npz
"""
import argparse
import base64
import json
import threading
import time

import numpy as np
import paho.mqtt.client as mqtt

import mqtt_security

FS = 4000           # Hz, after downsampling (ADXL355)
WIN = 4000          # samples per 1 s window
BPFO_FACTOR = 3.054  # x shaft speed, 6203 bearing (8 balls, 6.75 / 28.55 mm)
BPFI_FACTOR = 4.946
RES_HZ = 1200.0     # structural resonance excited by each impact


class SyntheticMachine:
    """Shaft harmonics + sensor noise + bearing impacts that ring a resonance."""

    def __init__(self, mode, severity, ramp_s, seed, rpm=1500):
        self.shaft = rpm / 60.0
        self.mode = mode
        self.severity = severity
        self.ramp_s = ramp_s
        self.rng = np.random.default_rng(seed)
        n = np.arange(int(0.015 * FS))
        self.kernel = np.exp(-n / FS / 0.002) * np.sin(2 * np.pi * RES_HZ * n / FS)

    def severity_at(self, k):
        if self.mode == "healthy":
            return 0.0
        if self.mode == "degrade":
            return self.severity * min(1.0, k / max(1.0, self.ramp_s))
        return self.severity

    def window(self, k):
        t = (np.arange(WIN) + k * WIN) / FS
        x = 0.02 * np.sin(2 * np.pi * self.shaft * t)
        x += 0.008 * np.sin(2 * np.pi * 2 * self.shaft * t + 0.7)
        x += self.rng.normal(0.0, 0.002, WIN)

        sev = self.severity_at(k)
        if sev > 0:
            inner = self.mode == "inner"
            period = FS / ((BPFI_FACTOR if inner else BPFO_FACTOR) * self.shaft)
            imp = np.zeros(WIN)
            pos = self.rng.uniform(0, period)
            while pos < WIN:
                i = int(pos)
                amp = self.rng.uniform(0.8, 1.2)
                if inner:  # load zone modulation once per shaft turn
                    amp *= 0.6 + 0.4 * np.cos(2 * np.pi * self.shaft * t[i])
                imp[i] += amp
                pos += period * (1 + self.rng.normal(0, 0.01))  # 1% slip
            x += 0.3 * sev * np.convolve(imp, self.kernel)[:WIN]

        fault = {"healthy": "none", "inner": "inner", "outer": "outer", "degrade": "outer"}[self.mode]
        return x.astype(np.float32), {"mode": self.mode, "fault": fault, "severity": round(sev, 3)}


class ReplayMachine:
    """Loops over real windows from export_replay.py (.npz) or a .npy array."""

    def __init__(self, path):
        self.condition = self.bearing = None
        if str(path).endswith(".npz"):
            z = np.load(path)
            arr = z["vib"]
            self.condition, self.bearing = str(z["condition"]), str(z["bearing"])
        else:
            arr = np.load(path)
        if arr.ndim == 1:
            arr = arr[: len(arr) // WIN * WIN].reshape(-1, WIN)
        if arr.ndim != 2 or arr.shape[1] != WIN:
            raise SystemExit(f"Replay file must have shape (n, {WIN}), got {arr.shape}")
        self.arr = arr.astype(np.float32)
        self.path = path

    def window(self, k):
        return self.arr[k % len(self.arr)], {"mode": "replay", "bearing": self.bearing,
                                             "file": self.path, "row": k % len(self.arr)}


def quick_stats(x):
    x = x.astype(np.float64)
    xc = x - x.mean()
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    m2 = np.mean(xc ** 2)
    kurt = float(np.mean(xc ** 4) / m2 ** 2) if m2 > 0 else 0.0  # Pearson: about 2 healthy (sine), above 5 with impacts
    return {"rms": round(rms, 6), "peak": round(peak, 6),
            "crest": round(peak / rms, 3) if rms > 0 else 0.0, "kurtosis": round(kurt, 3)}


def status_payload(state, machine):
    return json.dumps({"state": state, "machine": machine, "ts": int(time.time() * 1000)})


def main():
    ap = argparse.ArgumentParser(description="CO326 machine simulator (plain MQTT)")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--site", default="plant1")
    ap.add_argument("--machine", default="M1")
    ap.add_argument("--mode", choices=["healthy", "outer", "inner", "degrade"], default="healthy")
    ap.add_argument("--severity", type=float, default=0.5, help="fault size, 0 to about 1")
    ap.add_argument("--ramp", type=float, default=120, help="degrade mode: seconds to reach full severity")
    ap.add_argument("--replay", help=".npz from export_replay.py, or .npy of shape (n, 4000)")
    ap.add_argument("--condition", default="N15_M07_F10",
                    help="Paderborn operating condition (speed N15 = 1500 rpm, N09 = 900 rpm)")
    ap.add_argument("--rate", type=float, default=1.0, help="windows per second")
    ap.add_argument("--count", type=int, default=0, help="stop after N windows (0 = run until Ctrl+C)")
    ap.add_argument("--qos", type=int, choices=[0, 1], default=0, help="used only with --buffer 0")
    ap.add_argument("--buffer", type=int, default=600,
                    help="store and forward: keep up to N windows in memory while the broker is not "
                         "reachable and send them later (QoS 1). 0 = off: drop windows while offline")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.replay:
        source = ReplayMachine(args.replay)
        condition = source.condition or args.condition
    else:
        condition = args.condition
        source = SyntheticMachine(args.mode, args.severity, args.ramp, args.seed,
                                  rpm=int(condition[1:3]) * 100)

    base = f"co326/{args.site}/{args.machine}"
    t_vib, t_status = f"{base}/vibration", f"{base}/status"

    connected = threading.Event()
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"sim-{args.site}-{args.machine}")
    # Last Will: the broker publishes this if the simulator dies without a clean disconnect.
    client.will_set(t_status, status_payload("offline", args.machine), qos=1, retain=True)

    def on_connect(c, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            print(f"[sim] connect refused: {reason_code}")
            return
        print(f"[sim] connected to {args.host}:{port} as {c._client_id.decode()}")
        c.publish(t_status, status_payload("online", args.machine), qos=1, retain=True)
        connected.set()

    def on_disconnect(c, userdata, flags, reason_code, properties):
        connected.clear()
        print(f"[sim] disconnected: {reason_code}")

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.reconnect_delay_set(min_delay=1, max_delay=2)
    if args.buffer > 0:
        client.max_queued_messages_set(args.buffer)   # oldest data is kept; new data is refused when full

    port = mqtt_security.setup(client, "machines", args.port)
    try:
        client.connect(args.host, port, keepalive=30)
    except (ConnectionRefusedError, OSError) as e:
        raise SystemExit(f"[sim] cannot reach broker at {args.host} ({e}). Is Mosquitto running?")
    client.loop_start()
    if not connected.wait(10):
        client.loop_stop()
        raise SystemExit("[sim] no CONNACK within 10 s")

    period = 1.0 / args.rate
    next_t = time.monotonic()
    k = 0
    try:
        while args.count == 0 or k < args.count:
            x, truth = source.window(k)
            payload = {
                "ts": int(time.time() * 1000),
                "seq": k,
                "site": args.site,
                "machine": args.machine,
                "fs": FS,
                "condition": condition,
                "n": int(x.size),
                "unit": "g",
                "encoding": "float32_le_base64",
                "data": base64.b64encode(x.astype("<f4").tobytes()).decode("ascii"),
                "stats": quick_stats(x),
                "sim_truth": truth,  # ground truth for testing only, the gateway must not use it
            }
            body = json.dumps(payload)
            s = payload["stats"]
            if args.buffer > 0:
                # QoS 1: paho keeps the message until the broker confirms it, also across reconnects
                info = client.publish(t_vib, body, qos=1)
                state = "sent" if connected.is_set() else "buffered (broker not reachable)"
                if info.rc == mqtt.MQTT_ERR_QUEUE_SIZE:
                    state = "LOST, buffer full"
                print(f"[sim] {t_vib} seq={k} rms={s['rms']:.4f} kurt={s['kurtosis']:.2f} {state}")
            elif connected.is_set():
                client.publish(t_vib, body, qos=args.qos)
                print(f"[sim] {t_vib} seq={k} rms={s['rms']:.4f} kurt={s['kurtosis']:.2f} "
                      f"sev={truth.get('severity', '-')} {len(body) / 1024:.1f} KB")
            else:
                print(f"[sim] seq={k} LOST, broker not connected (no buffer)")
            k += 1
            next_t += period
            time.sleep(max(0.0, next_t - time.monotonic()))
    except KeyboardInterrupt:
        print("\n[sim] stopping")
    finally:
        # Clean shutdown: mark offline ourselves, so the broker does not send the Will.
        info = client.publish(t_status, status_payload("offline", args.machine), qos=1, retain=True)
        try:
            info.wait_for_publish(timeout=2)
        except Exception:
            pass
        client.disconnect()
        client.loop_stop()


if __name__ == "__main__":
    main()

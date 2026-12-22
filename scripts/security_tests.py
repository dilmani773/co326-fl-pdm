"""
Security tests for the broker (Phase 7, Evaluation goal 3, network part).

Each test tries one thing an attacker or a faulty device might do, and checks that the
broker stops it. Positive controls check that the allowed paths still work.
Needs the secure broker (MQTT_CONF=mosquitto_secure.conf) and the certificates.

  python scripts/security_tests.py
Output: results/security_tests.csv and a table on screen.
"""
import csv
import socket
import ssl
import sys
import threading
import time
from pathlib import Path

import paho.mqtt.client as mqtt

CERTS = Path(__file__).resolve().parents[1] / "security" / "certs"
HOST = "localhost"
OUT = Path("results/security_tests.csv")


def client(identity=None, ca="ca.crt", tls=True, cert_from=None):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"sectest-{identity or 'anon'}-{time.time_ns()}")
    if tls:
        kw = {"ca_certs": str(CERTS / ca), "cert_reqs": ssl.CERT_REQUIRED, "tls_version": ssl.PROTOCOL_TLS_CLIENT}
        if identity:
            name = cert_from or identity
            kw.update(certfile=str(CERTS / f"{name}.crt"), keyfile=str(CERTS / f"{name}.key"))
        c.tls_set(**kw)
    return c


def try_connect(c, port, timeout=4):
    """True if the broker accepted the MQTT connection."""
    ok = threading.Event()
    c.on_connect = lambda cl, u, f, rc, p: ok.set() if not rc.is_failure else None
    try:
        c.connect(HOST, port, keepalive=10)
    except (OSError, ssl.SSLError):
        return False
    c.loop_start()
    accepted = ok.wait(timeout)
    c.loop_stop()
    try:
        c.disconnect()
    except Exception:
        pass
    return accepted


def delivered(pub_id, sub_id, topic, wait=3.0):
    """Publish one message as pub_id; return True if a subscriber with sub_id gets it."""
    got = threading.Event()
    sub = client(sub_id)
    ready = threading.Event()
    sub.on_connect = lambda cl, u, f, rc, p: cl.subscribe(topic, qos=1)
    sub.on_subscribe = lambda cl, u, mid, rcs, p: ready.set()
    sub.on_message = lambda cl, u, m: got.set()
    sub.connect(HOST, 8883, keepalive=10)
    sub.loop_start()
    if not ready.wait(5):
        sub.loop_stop()
        raise SystemExit(f"subscriber {sub_id} could not subscribe")
    pub = client(pub_id)
    pub.connect(HOST, 8883, keepalive=10)
    pub.loop_start()
    time.sleep(0.3)
    pub.publish(topic, b"security test", qos=1)
    result = got.wait(wait)
    for c in (pub, sub):
        c.loop_stop()
        c.disconnect()
    return result


def plain_port_open():
    s = socket.socket()
    s.settimeout(2)
    try:
        s.connect((HOST, 1883))
        c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sectest-plain")
        return try_connect(c, 1883)
    except OSError:
        return False
    finally:
        s.close()


TESTS = [
    # (id, what is tried, expected outcome, function returning True if the attack WORKED)
    ("T1", "Connect with plain MQTT on port 1883 (no TLS)", "refused", lambda: plain_port_open()),
    ("T2", "Connect with TLS but no client certificate", "refused", lambda: try_connect(client(None), 8883)),
    ("T3", "Connect with a certificate from another CA (claims to be gateway1)", "refused",
     lambda: try_connect(client("gateway1", cert_from="rogue"), 8883)),
    ("T4", "Machine certificate sends a DCMD command to the gateway", "dropped by ACL",
     lambda: delivered("machines", "gateway1", "spBv1.0/co326/DCMD/gateway1/M1")),
    ("T5", "Machine certificate pretends to be the gateway (NBIRTH)", "dropped by ACL",
     lambda: delivered("machines", "monitor", "spBv1.0/co326/NBIRTH/gateway1")),
    ("T6", "Machine certificate reads plant data (spBv1.0/#)", "dropped by ACL",
     lambda: delivered("gateway1", "machines", "spBv1.0/co326/DDATA/gateway1/TEST")),
    ("T7", "Machine certificate replaces the FL model on co326/fl/model/latest", "dropped by ACL",
     lambda: delivered("machines", "gateway1", "co326/fl/model/latest")),
    ("T8", "FL site sends a reply in the name of another site", "dropped by ACL",
     lambda: delivered("site1", "fl-server", "co326/fl/reply/site2")),
]
CONTROLS = [
    ("C1", "Node RED sends a DCMD to the gateway", "delivered",
     lambda: delivered("nodered", "gateway1", "spBv1.0/co326/DCMD/gateway1/M1")),
    ("C2", "Gateway publishes DDATA, monitor reads it", "delivered",
     lambda: delivered("gateway1", "monitor", "spBv1.0/co326/DDATA/gateway1/TEST")),
    ("C3", "FL site sends its own reply to the server", "delivered",
     lambda: delivered("site1", "fl-server", "co326/fl/reply/site1")),
]


def main():
    if not (CERTS / "ca.crt").exists():
        sys.exit("No certificates. Run: python scripts/make_certs.py")
    rows = []
    print(f"{'id':3s} {'pass':4s}  test")
    for tid, what, expected, fn in TESTS + CONTROLS:
        worked = fn()
        ok = (not worked) if tid.startswith("T") else worked
        observed = ("delivered" if worked else "not delivered") if "ACL" in expected or tid.startswith("C") \
            else ("accepted" if worked else "refused")
        rows.append({"id": tid, "test": what, "expected": expected, "observed": observed,
                     "pass": "PASS" if ok else "FAIL"})
        print(f"{tid:3s} {'PASS' if ok else 'FAIL':4s}  {what}  (expected {expected}, observed {observed})")
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    n_fail = sum(r["pass"] == "FAIL" for r in rows)
    print(f"\n{len(rows) - n_fail}/{len(rows)} passed. Results: {OUT}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()

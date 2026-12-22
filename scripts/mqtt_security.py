"""
One place for MQTT security settings of every script (Phase 7).

Secure mode is on when CO326_TLS=1, set either in the environment or in the .env file
at the repo root. Then each client:
  * connects to port 8883 (TLS 1.2 or newer) instead of 1883,
  * checks the broker certificate against security/certs/ca.crt,
  * shows its own client certificate security/certs/<identity>.crt.
The broker uses the certificate name as the MQTT user name, and its ACL decides
which topics that user may read and write.

Usage in a script:
    import mqtt_security
    port = mqtt_security.setup(client, "gateway1", args.port)
    client.connect(args.host, port)
"""
import os
import ssl
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CERTS = ROOT / "security" / "certs"


def _dotenv(key):
    f = ROOT / ".env"
    if not f.exists():
        return None
    for line in f.read_text().splitlines():
        if line.strip().startswith(key + "="):
            return line.split("=", 1)[1].strip()
    return None


def enabled():
    v = os.environ.get("CO326_TLS")
    if v is None:
        v = _dotenv("CO326_TLS")
    return str(v).strip() in ("1", "true", "yes", "on")


def setup(client, identity, port=1883, cert_dir=None):
    """Turn on TLS with the client certificate of `identity` when secure mode is on.
    Returns the port to connect to (8883 instead of 1883 in secure mode)."""
    if not enabled():
        return port
    d = Path(cert_dir) if cert_dir else CERTS
    ca, crt, key = d / "ca.crt", d / f"{identity}.crt", d / f"{identity}.key"
    for f in (ca, crt, key):
        if not f.exists():
            raise SystemExit(f"[security] missing {f}. Run: python scripts/make_certs.py")
    client.tls_set(ca_certs=str(ca), certfile=str(crt), keyfile=str(key),
                   cert_reqs=ssl.CERT_REQUIRED, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    return 8883 if port == 1883 else port

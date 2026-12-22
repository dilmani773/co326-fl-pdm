"""
Make the certificates and the broker ACL for the CO326 plant (Phase 7).

Creates in security/certs/ (this folder is in .gitignore, keys never go to git):
  ca.crt, ca.key              the plant's own certificate authority (CA)
  broker.crt, broker.key      Mosquitto; valid for localhost, 127.0.0.1 and mosquitto (Docker name)
  <client>.crt, <client>.key  one per MQTT client; the certificate name (CN) is its MQTT user name
  rogue_ca.crt, rogue.crt/.key  a client signed by ANOTHER CA, only for the security tests
and docker/mosquitto/acl (who may read and write which topics).

  python scripts/make_certs.py
  python scripts/make_certs.py --force      (make new ones; old clients then stop working)

Clients: machines (all simulators), gateway1, nodered, monitor, fl-server, site1..site4, val
"""
import argparse
import datetime as dt
import ipaddress
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

OUT = Path("security/certs")
ACL = Path("docker/mosquitto/acl")
DAYS = 825
CLIENTS = ["machines", "gateway1", "nodered", "monitor", "fl-server", "site1", "site2", "site3", "site4", "val"]


def key():
    return ec.generate_private_key(ec.SECP256R1())


def name(cn):
    return x509.Name([x509.NameAttribute(NameOID.ORGANIZATION_NAME, "CO326 plant"),
                      x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def save(path, k, cert):
    path.with_suffix(".key").write_bytes(k.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    path.with_suffix(".crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def make_ca(cn):
    k = key()
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name(cn)).issuer_name(name(cn))
            .public_key(k.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=DAYS))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                         content_commitment=False, key_encipherment=False, data_encipherment=False,
                                         key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
            .sign(k, hashes.SHA256()))
    return k, cert


def make_leaf(cn, ca_key, ca_cert, server=False):
    k = key()
    now = dt.datetime.now(dt.timezone.utc)
    b = (x509.CertificateBuilder().subject_name(name(cn)).issuer_name(ca_cert.subject)
         .public_key(k.public_key()).serial_number(x509.random_serial_number())
         .not_valid_before(now - dt.timedelta(minutes=5)).not_valid_after(now + dt.timedelta(days=DAYS))
         .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
         .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH if server
                                               else ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False))
    if server:
        b = b.add_extension(x509.SubjectAlternativeName([
            x509.DNSName("localhost"), x509.DNSName("mosquitto"),
            x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
    return k, b.sign(ca_key, hashes.SHA256())


ACL_TEXT = """# Mosquitto ACL for the CO326 plant (made by scripts/make_certs.py).
# The user name is the CN of the client certificate (use_identity_as_username).
# Anything not listed here is denied.

# Simulated machines (sensors): only their own raw data and status
user machines
topic write co326/+/+/vibration
topic write co326/+/+/cycle
topic write co326/+/+/status

# Edge gateway (Sparkplug B edge node gateway1)
user gateway1
topic read co326/+/+/vibration
topic read co326/+/+/cycle
topic read co326/+/+/status
topic write spBv1.0/co326/NBIRTH/gateway1
topic write spBv1.0/co326/NDEATH/gateway1
topic write spBv1.0/co326/DBIRTH/gateway1/+
topic write spBv1.0/co326/DDATA/gateway1/+
topic write spBv1.0/co326/DDEATH/gateway1/+
topic read spBv1.0/co326/NCMD/gateway1
topic read spBv1.0/co326/DCMD/gateway1/+
topic read co326/fl/model/latest

# Digital twin (Sparkplug host application): reads all, sends commands
user nodered
topic read spBv1.0/co326/#
topic write spBv1.0/co326/NCMD/+
topic write spBv1.0/co326/DCMD/+/+

# Engineer tools (spb_monitor.py, check_sub.py): read only, plus rebirth requests
user monitor
topic read spBv1.0/co326/#
topic read co326/+/+/vibration
topic read co326/+/+/cycle
topic read co326/+/+/status
topic write spBv1.0/co326/NCMD/+

# Federated learning server
user fl-server
topic write co326/fl/server/status
topic write co326/fl/cmd
topic write co326/fl/model/latest
topic read co326/fl/client/+/status
topic read co326/fl/reply/+
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "ca.crt").exists() and not a.force:
        print(f"{OUT}/ca.crt exists. Keeping the certificates (use --force to make new ones).")
    else:
        ca_key, ca_cert = make_ca("CO326 plant CA")
        save(OUT / "ca", ca_key, ca_cert)
        save(OUT / "broker", *make_leaf("broker", ca_key, ca_cert, server=True))
        for c in CLIENTS:
            save(OUT / c, *make_leaf(c, ca_key, ca_cert))
        # a second, untrusted CA and a client it signs: only for the security tests
        r_key, r_cert = make_ca("Rogue CA")
        save(OUT / "rogue_ca", r_key, r_cert)
        save(OUT / "rogue", *make_leaf("gateway1", r_key, r_cert))   # claims to be gateway1
        print(f"Made CA, broker and {len(CLIENTS)} client certificates in {OUT}")

    sites = [c for c in CLIENTS if c.startswith("site") or c == "val"]
    text = ACL_TEXT + "\n# Federated learning sites: commands in, their own replies and status out\n"
    for s in sites:
        text += (f"user {s}\ntopic read co326/fl/cmd\ntopic write co326/fl/reply/{s}\n"
                 f"topic write co326/fl/client/{s}/status\n\n")
    ACL.parent.mkdir(parents=True, exist_ok=True)
    ACL.write_text(text)
    print(f"Wrote {ACL}")


if __name__ == "__main__":
    main()

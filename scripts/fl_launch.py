"""
Start one FL training over MQTT for one fold: the server and one client process per site.
Each process talks only through the MQTT broker (Mosquitto must be running).

Fold k (same as train_fl.py): 4 train bearings = 4 train sites, 1 val bearing = val site.

  python scripts/fl_launch.py --fold 1
  python scripts/fl_launch.py --fold 1 --agg fedavg --alarm-rule max
  python scripts/fl_launch.py --fold 1 --drop-rate 0.3      (each site skips 30% of rounds)

Logs: results/fl_mqtt/fold<k>_seed<s>/<process>.log
Then it runs eval_model.py on the new model.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_central import FEATURES, make_fold  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--local-epochs", type=int, default=10)
    ap.add_argument("--agg", choices=["fedavg", "median", "trimmed", "krum"], default="median")
    ap.add_argument("--alarm-rule", choices=["max", "trim"], default="trim")
    ap.add_argument("--drop-rate", type=float, default=0.0)
    ap.add_argument("--round-timeout", type=float, default=30)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--exclude", nargs="*", default=["KA04", "KI16", "KB24"],
                    help="also evaluate without these bearings (train_attack.py poison set)")
    a = ap.parse_args()

    _, test_h, val_h, train_h = make_fold(pd.read_csv(FEATURES), a.fold - 1)
    tag = f"fold{a.fold}_seed{a.seed}_{a.agg}_{a.alarm_rule}" + (f"_drop{a.drop_rate:g}" if a.drop_rate else "")
    logdir = Path("results/fl_mqtt") / tag
    logdir.mkdir(parents=True, exist_ok=True)
    model_out = Path("models") / f"fl_{tag}.json"
    py = [sys.executable, "-u"]
    common = ["--host", a.host, "--port", str(a.port), "--seed", str(a.seed)]

    sites = [f"site{i + 1}" for i in range(len(train_h))]
    print(f"Fold {a.fold}: train sites {dict(zip(sites, train_h))}, val site {val_h}, test healthy {test_h}")
    procs, files = [], []

    def start(name, args):
        f = open(logdir / f"{name}.log", "w")
        files.append(f)
        procs.append(subprocess.Popen(py + args, stdout=f, stderr=subprocess.STDOUT))

    for s, b in zip(sites, train_h):
        start(s, [str(HERE / "fl_client.py"), "--site", s, "--bearing", b,
                  "--drop-rate", str(a.drop_rate)] + common)
    start("val", [str(HERE / "fl_client.py"), "--site", "val", "--bearing", val_h, "--role", "val"] + common)
    time.sleep(1)
    server_args = [str(HERE / "fl_server.py"), "--sites", *sites, "--val-site", "val",
                   "--rounds", str(a.rounds), "--local-epochs", str(a.local_epochs),
                   "--agg", a.agg, "--alarm-rule", a.alarm_rule,
                   "--round-timeout", str(a.round_timeout), "--name", f"fl_{tag}",
                   "--out", str(model_out), "--log", str(logdir / "rounds.csv")] + common
    print("Running server (output below)\n")
    server = subprocess.run(py + server_args)

    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.terminate()
    for f in files:
        f.close()
    if server.returncode != 0:
        raise SystemExit(f"Server failed. See the logs in {logdir}")

    print(f"\nClient logs: {logdir}\n")
    subprocess.run(py + [str(HERE / "eval_model.py"), "--model", str(model_out), "--fold", str(a.fold),
                         "--out", str(logdir / "eval.json")])
    if a.exclude:
        print()
        subprocess.run(py + [str(HERE / "eval_model.py"), "--model", str(model_out), "--fold", str(a.fold),
                             "--out", str(logdir / "eval_excl.json"), "--exclude", *a.exclude])


if __name__ == "__main__":
    main()

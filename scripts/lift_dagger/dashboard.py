"""Read-only, loopback-only Lift monitor. Run from the run directory."""

import json
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

root = Path.cwd()


def read(p, default=None):
    path = root / p
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def log(p):
    return (root / p).read_text() if (root / p).exists() else ""


def score(p):
    d = read(p)
    if not d:
        return None
    keys = [
        "total",
        "successes",
        "success_rate",
        "grasp_rate",
        "pickup_rate_by_300",
        "height_success_rate_by_300",
        "mean_hold_s",
        "hold_1s_rate",
        "clip_rate",
        "wilson_95",
    ]
    return {k: d[k] for k in keys}


def state():
    extended = (root / "dagger/run-10.json").exists()
    limit = 10 if extended else 5
    logfile = "dagger-10.log" if extended else "dagger.log"
    results = [
        {
            "round": 0,
            "val": read("bc/offline.json")["l1"],
            "score": score("bc/validation-001.json"),
            "train": None,
        }
    ]
    status = "Waiting for student rollouts"
    idx = 1
    completed = 0
    for n in range(1, limit + 1):
        prefix = f"dagger/round-{n}"
        if not (root / prefix).exists():
            break
        idx = n
        train = read(prefix + "/loss.json", {}).get("l1")
        val = read(prefix + "/offline.json", {}).get("l1")
        report = score(prefix + "/validation.json")
        if report:
            completed += 1
        results.append({"round": n, "train": train, "val": val, "score": report})
        matches = re.findall(r"round-" + str(n) + r" (\d+) 100 ", log(logfile))
        count = int(matches[-1]) if matches else 0
        status = f"Collecting rollouts · {count} / 100"
        if (root / prefix / "errors.json").exists():
            status = "Training on corrections"
        if train is not None:
            status = "Validating checkpoint"
        if report:
            status = "Round complete"
    test = {s: score(f"dagger/test-{s}.json") for s in ("bc", "selected", "last")}
    if completed == limit:
        status = "Testing on 300 new seeds"
    if "COMPLETE " in log(logfile):
        status = "Training and evaluation complete"
    if "Stopped at" in log("continue.log"):
        status = "Process stopped"

    def points(folder):
        values = [json.loads(l) for l in log(folder + "/progress.jsonl").splitlines() if l.strip()]
        return [[r["episodes"], r["l1"]] for r in values]

    replayval = sorted(
        [[int(p.stem.split("-")[1]), read(p)["l1"]] for p in (root / "loss-replay").glob("val-*.json")]
    )
    return {
        "expert": read("bc/run.json", {}).get("expert", 4),
        "limit": limit,
        "stage": status,
        "round": idx,
        "completed": completed,
        "rounds": results,
        "test": test,
        "extra": {s: score(f"dagger/test-10-{s}.json") for s in ("parent", "selected", "last")},
        "bc": points("bc"),
        "repeat": points("loss-replay"),
        "repeatval": replayval,
        "best": read(
            "dagger/best-10.json" if extended else "dagger/best.json", {"round": 5 if extended else 0}
        )["round"],
        "initial_best": read("dagger/best.json", {"round": 0})["round"],
        "updated": (root / logfile if (root / logfile).exists() else root / "bc/validation-001.json")
        .stat()
        .st_mtime,
        "now": time.time(),
    }


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        route = urlsplit(self.path).path
        if route == "/metrics.json":
            body = json.dumps(state(), allow_nan=False).encode()
            mime = "application/json"
        elif route in ["/", "/losses.csv", "/loss-curves.svg", "/loss-curves.png"]:
            p = Path(__file__).with_name("dashboard.html") if route == "/" else root / route[1:]
            if not p.exists():
                return self.send_error(404)
            body = p.read_bytes()
            mime = {
                ".html": "text/html; charset=utf-8",
                ".csv": "text/csv",
                ".png": "image/png",
                ".svg": "image/svg+xml",
            }[p.suffix]
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    import argparse
    import subprocess
    import threading

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    def refresh():
        previous = None
        while True:
            snapshots = tuple(
                sorted((f, f.stat().st_mtime_ns) for f in (root / "dagger").glob("round-*/*.json"))
            )
            if snapshots != previous:
                subprocess.run([sys.executable, "-m", "scripts.lift_dagger.plot_losses"], check=True)
                previous = snapshots
            time.sleep(15)

    if not (root / "bc/validation-001.json").is_file():
        parser.error("Run in a completed BC directory containing bc/validation-001.json")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=refresh, daemon=True).start()
    server.serve_forever()

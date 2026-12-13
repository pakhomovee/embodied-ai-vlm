"""Render training progress from one or more run directories."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


ASSETS = Path(__file__).with_name("assets")
VALIDATION = re.compile(r"validation-(\d+)\.json")
METRICS = ("train_nll", "validation_nll", "train_l1", "validation_l1", "copy_l1",
           "clip_rate", "grip_gap_pp", "grip_losses", "stalled", "jitter", "train_kl",
           "train_latent_variance", "train_reconstruction", "validation_reconstruction",
           "grip_approach", "grip_closure", "grip_lift", "grip_carry", "grip_release", "grip_hold",
           "arm_approach", "arm_closure", "arm_lift", "arm_carry", "arm_release", "arm_hold",
           "reward", "loss", "kl", "collection_steps_s", "transitions")
EPISODE_METRICS = ("steps", "first_crossing_s", "bottom_height_m", "longest_hold_s",
                   "center_offset_m", "stable_s")


def number(value):
    return value if type(value) in (float, int) and math.isfinite(value) else None


def counts(values):
    if not isinstance(values, dict):
        return {}
    return {key: value for key, value in values.items() if type(value) is int and value >= 0}


def read_object(path, warnings):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        return value
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        warnings.append(f"{path.parent.name}/{path.name} could not be read.")
        return {}


def read_metrics(path, warnings):
    try:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    except FileNotFoundError:
        return []
    except (OSError, UnicodeError):
        warnings.append(f"{path.parent.name}/{path.name} could not be read.")
        return []
    rows = []
    for index, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected an object")
            stage = "ppo" if "update" in row else "bc"
            step = row.get("update" if stage == "ppo" else "epoch")
            if type(step) is not int or step < 1:
                raise ValueError("invalid step")
        except ValueError:
            if index != len(lines) or line.endswith("\n"):
                warnings.append(f"{path.parent.name}/{path.name} line {index} was skipped.")
            continue
        rows.append((stage, step, {**{key: number(row.get(key)) for key in METRICS},
                                    "outcomes": counts(row.get("outcomes"))}))
    return rows


def protocol_id(environment):
    if not environment or not isinstance(environment, dict):
        return None
    canonical = json.dumps(environment, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def report(path, warnings, task, environment=None):
    value = read_object(path, warnings)
    if not value:
        return None
    if value.get("handoff"):
        warnings.append(f"{path.parent.name}/{path.name} is an expert handoff diagnostic.")
        return None
    if value.get("task", task) != task:
        warnings.append(f"{path.parent.name}/{path.name} belongs to another task.")
        return None
    total, successes = value.get("total"), value.get("successes")
    if type(total) is not int or type(successes) is not int or not 0 <= successes <= total or total < 1:
        warnings.append(f"{path.parent.name}/{path.name} has invalid trial counts.")
        return None
    raw_episodes = value.get("episodes")
    episodes = []
    if isinstance(raw_episodes, list):
        for row in raw_episodes:
            if not isinstance(row, dict) or type(row.get("seed")) not in (str, int):
                continue
            episodes.append({
                "seed": str(row["seed"]), "reason": str(row.get("reason") or "unknown"),
                **{key: number(row.get(key)) for key in EPISODE_METRICS},
                "hold_interruptions": counts(row.get("hold_interruptions")),
            })
    bounds = value.get("wilson_95")
    interval = None
    if isinstance(bounds, list) and len(bounds) == 2:
        lo, hi = map(number, bounds)
        if lo is not None and hi is not None and 0 <= lo <= successes / total <= hi <= 1:
            interval = [lo, hi]
    settings = value.get("environment", environment)
    if not isinstance(settings, dict):
        settings = {}
    return {"successes": successes, "total": total, "rate": successes / total, "interval": interval,
            "height_rate": number(value.get("height_success_rate_by_300")),
            "pickup_rate": number(value.get("pickup_rate_by_300")),
            "early_pickup": number(value.get("pickup_rate_by_225")),
            "clip_rate": number(value.get("clip_rate")), "gap": number(value.get("grip_gap_pp")),
            "grasp_rate": number(value.get("grasp_rate")), "contact_rate": number(value.get("contact_rate")),
            "protocol": protocol_id(settings), "checkpoint": value.get("checkpoint"),
            "thresholds": {key: number(settings.get(key)) for key in
                           ("hold_s", "dwell_s", "center_tolerance_m")},
            "episodes": episodes}


def best_validation(directory, warnings, stage, options, validations, metrics):
    """Prefer the trainer's saved decision. Reconstruct older runs using the same tie-break."""
    chunk = stage == "bc" and options.get("architecture") in ("chunk", "act")
    loss_key = "validation_l1" if chunk else "validation_nll"
    if stage == "bc":
        saved = read_object(directory / "best.json", warnings)
        if saved and type(saved.get("epoch")) is int and number(saved.get("value")) is not None:
            return {"step": saved["epoch"], "metric": saved.get("metric"), "value": saved["value"]}
        if options.get("evaluation_episodes") == 0:
            losses = [(row[loss_key], step) for step, row in metrics.items() if row[loss_key] is not None]
            if not losses:
                return None
            loss, step = min(losses)
            return {"step": step, "metric": loss_key, "value": loss}
    pickup = stage == "bc" and options.get("pickup_only")
    field = "pickup_rate" if pickup else "rate"
    candidates = [row for row in validations if row[field] is not None]
    if not candidates:
        return None

    def score(row):
        loss = metrics.get(row["step"], {}).get(loss_key)
        tie = ()
        if chunk:
            names = (["pickup_rate"] if not pickup else []) + ["grasp_rate", "contact_rate"]
            tie = tuple(row[k] if row[k] is not None else -math.inf for k in names)
        return (row[field], *tie, -loss if stage == "bc" and loss is not None else -math.inf)

    best = max(candidates, key=score)
    return {"step": best["step"], "metric": "pickup_rate_by_300" if pickup else "success_rate",
            "value": best[field]}


def load_run(directory, run_id, warnings):
    run = read_object(directory / "run.json", warnings)
    task = run.get("task")
    if task not in ("lift", "stack"):
        warnings.append(f"{directory.name} is waiting for a Lift or Stack run.json.")
        return None
    rows = read_metrics(directory / "metrics.jsonl", warnings)
    args = run.get("arguments")
    checkpoint = args.get("bc_checkpoint") if isinstance(args, dict) else None
    stage = run.get("stage")
    if stage not in ("bc", "ppo"):
        stage = rows[0][0] if rows else "ppo" if checkpoint else "bc"
    latest = {step: row for row_stage, step, row in rows if row_stage == stage}
    environment = run.get("environment") or {}
    validations = []
    for path in directory.glob("validation-*.json"):
        match = VALIDATION.fullmatch(path.name)
        if match and (result := report(path, warnings, task, environment)) is not None:
            validations.append({"step": int(match[1]), **result})
    validations.sort(key=lambda result: result["step"])
    dataset = read_object(directory / "dataset.json", warnings).get("episodes")
    split = Counter(row.get("split") for row in dataset if isinstance(row, dict)
                    and row.get("split") in ("train", "validation")
                    and row.get("used_steps", row.get("pickup_prefix_steps", 1))) if isinstance(dataset, list) else {}
    stages = run.get("training")
    options = stages.get(stage) if isinstance(stages, dict) else None
    if not isinstance(options, dict):
        options = {}
    return {
        "id": run_id, "name": directory.name, "task": task, "stage": stage,
        "seed": run.get("seed"), "device": run.get("device"),
        "budget": number(options.get("updates" if stage == "ppo" else "epochs")),
        "target_kl": number(options.get("target_kl")), "dataset": dict(split),
        "best": best_validation(directory, warnings, stage, options, validations, latest),
        "metrics": [{"step": step, **latest[step]} for step in sorted(latest)],
        "validation": validations, "test": report(directory / "test.json", warnings, task),
        "development": report(directory / "development.json", warnings, task),
        "pickup_development": report(directory / "development-pickup.json", warnings, task),
        "confirmation": report(directory / "confirmation.json", warnings, task),
    }


def load_progress(directories):
    warnings = []
    runs = [run for index, path in enumerate(directories) if (run := load_run(path, str(index), warnings))]
    return {"as_of": datetime.now(timezone.utc).isoformat(timespec="seconds"), "runs": runs,
            "warnings": list(dict.fromkeys(warnings))}


def render(data, live=False):
    # Escape '<' so a value containing '</script>' remains inside the JSON block.
    inline = json.dumps(data, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return ((ASSETS / "progress.html").read_text(encoding="utf-8")
            .replace("/* DASHBOARD_CSS */", (ASSETS / "progress.css").read_text(encoding="utf-8"))
            .replace("/* DASHBOARD_JS */", (ASSETS / "progress.js").read_text(encoding="utf-8"))
            .replace("DASHBOARD_MODE", "live" if live else "snapshot")
            .replace("DASHBOARD_DATA", inline))


def write_snapshot(path, html):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(html)
            file.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def serve(directories, port):
    class DashboardHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in {"/", "/data.json"}:
                self.send_error(404)
                return
            data = load_progress(directories)
            if self.path == "/":
                body, content_type = render(data, live=True), "text/html"
            else:
                body, content_type = json.dumps(data, allow_nan=False), "application/json"
            payload = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler) as server:
        print(f"Training progress at http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Run directories containing run.json")
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, help="HTML snapshot (default runs/training-progress.html)")
    destination.add_argument("--serve", type=int, metavar="PORT", help="Serve a live dashboard on loopback")
    args = parser.parse_args(argv)
    directories = list(dict.fromkeys(path.resolve() for path in args.runs))
    if args.serve is not None:
        if not 0 <= args.serve <= 65535:
            parser.error("--serve requires a port in 0–65535")
        serve(directories, args.serve)
    else:
        output = args.output or Path("runs/training-progress.html")
        if output.suffix.lower() != ".html":
            parser.error("--output requires an .html filename")
        write_snapshot(output, render(load_progress(directories)))
        print(output.resolve())

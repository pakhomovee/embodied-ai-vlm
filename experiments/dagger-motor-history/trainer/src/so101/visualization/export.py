"""Build a portable study archive from the same public data that drives the dashboard."""
import csv
from io import BytesIO, StringIO
import json
from zipfile import ZIP_DEFLATED, ZipFile


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
IDENTITY = ("task", "name", "group", "stage", "device", "training_seed", "step", "selected_epoch", "checkpoint", "run_id",
            "checkpoint_sha256", "protocol", "verified", "handoff")
README = """SO-101 study export

Open dashboard.html in a browser. It works offline. results.json contains the same data.
Only tables with observations are included. Empty cells mean unavailable, and zero means measured zero.
Rates are fractions from 0 to 1. pickup_rate means pickup by step 300. rate means full task success.
Gripper errors use percentage points. Arm errors use degrees. Distances use metres and durations use
seconds unless the column specifies ms. Camera swaps report normalized chunk L1.

Use task, name, group, step, checkpoint and execution mode to identify an evaluation.
The run_id column links training rows and their evaluations. Seed is the simulator reset,
and training_seed is the optimizer and sampling seed. Compare like groups with matching
protocols and verified seed sets. Handoffs include an expert prefix and are diagnostic only.
Replays report the first divergent step per field. Blank differences mean no detected divergence.
No raw images, videos, simulator states or model weights are required.
"""


def flatten(record, prefix=""):
    """Turn metric dictionaries and fixed-size joint arrays into spreadsheet columns."""
    for key, value in record.items():
        name = prefix + key
        if isinstance(value, dict):
            yield from flatten(value, name + "_")
        elif isinstance(value, list):
            labels = ("low", "high") if key == "interval" else JOINTS if key.endswith("_mae") else ()
            if len(labels) == len(value):
                for label, item in zip(labels, value):
                    yield name + "_" + label, item
            else:
                yield name, json.dumps(value)
        else:
            yield name, value


def safe_cell(value):
    # CSV readers may interpret a user-supplied run name as a formula.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def csv_bytes(rows):
    flat = [dict(flatten(row)) for row in rows]
    if not flat:
        return None
    fields = list(dict.fromkeys(k for row in flat for k in row))
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow([safe_cell(k) for k in fields])
    for row in flat:
        writer.writerow([safe_cell(row.get(k)) for k in fields])
    return stream.getvalue().encode("utf-8-sig")


def tables(data):
    runs = data["runs"]
    yield "runs", ({"run_id": run["id"], **{k: v for k, v in run.items() if k not in ("id", "metrics")}}
                   for run in runs)
    yield "metrics", (dict(run_id=run["id"], name=run["name"], task=run["task"], stage=run["stage"],
                           training_seed=run["seed"], **row) for run in runs for row in run["metrics"])
    reports = data["evaluations"]
    yield "summary", ({k: v for k, v in r.items() if k != "episodes"} for r in reports)
    yield "episodes", ({**{k: r.get(k) for k in IDENTITY}, "execution": r["execution"], **row}
                       for r in reports for row in r["episodes"])
    for key in ("paired", "offline", "swaps", "checks", "replays", "history"):
        yield key, data[key]


def archive(data, html):
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("README.txt", README)
        bundle.writestr("dashboard.html", html)
        bundle.writestr("results.json", json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2))
        for name, rows in tables(data):
            if content := csv_bytes(rows):
                bundle.writestr(name + ".csv", content)
    return output.getvalue()

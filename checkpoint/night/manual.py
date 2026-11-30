"""Run the outstanding frozen GPU shards and gated revision on an allocated GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

from . import worker

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def records(name):
    return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]


def plan():
    # The submitted configuration is frozen. A repair replaces its original job.
    ledger = {row["sha"]: row for row in json.loads((ROOT / "resource-ledger.json").read_text())}
    repairs = {row["prior_sha"]: row for row in records("repairs.jsonl")}
    for row in records("submissions.jsonl") + records("development-retries.jsonl"):
        while row["sha"] in repairs:
            row = repairs[row["sha"]]
        job = ledger[row["sha"]]
        if job["status"] == "passed":
            continue
        yield str(job["id"]), row["config"]


def run_job(label, config):
    out = ROOT.parent / "jobs" / f"t4-manual-{label}" / "results"
    done = out / "complete.json"
    if done.exists():
        if json.loads(done.read_text()) != config:
            raise RuntimeError(f"Configuration changed for {label}")
        return
    print(f"Running manual shard {label}", flush=True)
    os.environ["CRAFTAX_OUTPUT_DIR"] = str(out)
    worker.main(config, install=False)
    marker = done.with_suffix(".tmp")
    marker.write_text(json.dumps(config))
    marker.replace(done)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    os.chdir(REPO)
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for name, digest in manifest["hashes"].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Frozen input mismatch: {name}")
    jobs = list(plan())
    print(f"{len(jobs)} frozen and development shards, then the reserved-map revision", flush=True)
    if args.plan:
        print("Job IDs:", ", ".join(label for label, _ in jobs))
        return
    os.environ.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for label, config in jobs:
        run_job(label, config)
    subprocess.run([sys.executable, "-m", "checkpoint.night.analysis"], check=True)
    from .followup import main as select_revision
    select_revision(manual=True)
    run_job("revision", json.loads((ROOT / "revision-job.json").read_text()))

    folders = [ROOT.parent / "jobs" / f"t4-manual-{label}" for label, _ in jobs]
    folders.append(ROOT.parent / "jobs/t4-manual-revision")
    files = [ROOT / "revision-decision.json", ROOT / "revision-job.json"]
    for case in json.loads((ROOT / "cases.json").read_text()):
        if case["split"] == "revision":
            files.extend((ROOT / "results").glob(case["id"] + "-*.json.gz"))
    dest = REPO / "manual-t4-results.tar.gz"
    with tarfile.open(dest.with_suffix(".tmp"), "w:gz") as archive:
        for path in folders + files:
            archive.add(path, arcname=path.relative_to(REPO))
    dest.with_suffix(".tmp").replace(dest)
    print(f"Return {dest}", flush=True)


if __name__ == "__main__":
    main()

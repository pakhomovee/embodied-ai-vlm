"""Retry a missing queue shard by its exact configuration after allocation/transfer failure."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main(job):
    queue=json.loads(Path("gpu-queue/status.json").read_text())
    entry=next(r for r in queue if r["id"]==job)
    assert entry["status"]=="failed" and ("'new'" in entry["error"] or "'download'" in entry["error"]),entry
    assert not Path(f"gpu-queue/job-{job}-outputs.tar.gz").exists(),"Inspect partial archive first"
    log=ROOT/"repairs.jsonl"
    previous=[json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    if any(r["prior_sha"]==entry["sha"] for r in previous):return
    known=previous+[json.loads(s) for path in [ROOT/"submissions.jsonl",ROOT/"development-retries.jsonl"] for s in path.read_text().splitlines()]
    config=next(r["config"] for r in known if r["sha"]==entry["sha"])
    path=ROOT/"submissions"/f"repair-{job}.json";path.write_text(json.dumps(config))
    sha=subprocess.check_output([sys.executable,"-m","checkpoint.night.submit",str(path)],text=True).strip()
    with log.open("a") as f:print(json.dumps(dict(job=job,prior_sha=entry["sha"],sha=sha,config=config)),file=f)
    print(sha)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("job",type=int);main(a.parse_args().job)

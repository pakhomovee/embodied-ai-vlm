"""Resume outstanding evaluation shards serially once the T4 service can allocate again."""
import json
import subprocess
import sys
import time
from pathlib import Path
from .repair import main as repair
from .analysis import ROOT


def main():
    def records(name):
        p=ROOT/name
        return list(map(json.loads,p.read_text().splitlines())) if p.exists() else []
    def queue():
        return {q["sha"]:q for q in json.loads(Path("gpu-queue/status.json").read_text())}
    repairs={r["prior_sha"]:r["sha"] for r in records("repairs.jsonl")}
    for job in records("submissions.jsonl")+records("development-retries.jsonl"):
        sha=job["sha"]
        while sha in repairs:sha=repairs[sha]
        q=queue()[sha]
        if q["status"]=="failed":
            repair(q["id"])
            sha=records("repairs.jsonl")[-1]["sha"]
        while True:
            q=queue().get(sha,{})
            if q.get("status")=="failed":raise SystemExit(f"Queue failed on {q['id']}: {q['error']}")
            if q.get("status")=="passed" and Path(f"gpu-queue/job-{q['id']}-outputs.tar.gz").exists():break
            time.sleep(30)
        subprocess.run([sys.executable,".runtime/collect-gpu.py"],stdout=subprocess.DEVNULL,check=True)
    for module in ("analysis","report","replays","followup"):
        subprocess.run([sys.executable,"-m","checkpoint.night."+module],check=True)
    subprocess.run([sys.executable,"-m","checkpoint.night.monitor"],check=True)

if __name__=="__main__":main()

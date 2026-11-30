"""Collect completed shards, refresh the evidence, and launch Phase D after Phase C."""
import json
import subprocess
import sys
import time
from pathlib import Path
from .analysis import ROOT

def run(module,*args):
    subprocess.run([sys.executable,"-m","checkpoint.night."+module,*args],check=True)

def main():
    published=[json.loads(line)["sha"] for line in (ROOT/"submissions.jsonl").read_text().splitlines()]
    assert len(published)==24
    observed=set()
    while True:
        queue=json.loads(Path("gpu-queue/status.json").read_text())
        retry=ROOT/"development-retries.jsonl"
        extra=[json.loads(line)["sha"] for line in retry.read_text().splitlines()] if retry.exists() else []
        repairs=ROOT/"repairs.jsonl"
        repl=list(map(json.loads,repairs.read_text().splitlines())) if repairs.exists() else []
        superseded={r["prior_sha"] for r in repl}
        all_sha=set(published+extra+[r["sha"] for r in repl])-superseded
        selected=[q for q in queue if q["sha"] in all_sha or q["id"]==17]
        decision=ROOT/"revision-decision.json"
        revision=json.loads(decision.read_text()).get("sha") if decision.exists() else None
        selected.extend(q for q in queue if q["sha"]==revision)
        terminal={q["id"] for q in selected if q["status"] in ("passed","failed") and
                  Path(f"gpu-queue/job-{q['id']}-outputs.tar.gz").exists()}
        if terminal-observed:
            subprocess.run([sys.executable,".runtime/collect-gpu.py"],check=True,stdout=subprocess.DEVNULL)
            run("analysis");run("report")
            observed=terminal
            print("Collected jobs",sorted(terminal),flush=True)
        failed=[(q["id"],q["error"]) for q in selected if q["status"]=="failed"]
        if failed and all(q["status"] in ("failed","passed") for q in selected):
            raise RuntimeError(f"Queue drained with missing shards: {failed}")
        if len(extra)==16 and len(selected)>=41 and all(q["id"] in terminal for q in selected):
            if not revision:
                run("replays")
                run("followup")
            else:
                if any(q["sha"]==revision for q in selected):
                    run("analysis");run("report");run("replays")
                    print("Frozen and revision benchmarks collected.",flush=True)
                    return
        time.sleep(30)

if __name__=="__main__":main()

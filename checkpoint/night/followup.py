"""Select one development failure after the complete frozen comparison and publish its revision."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from .analysis import ROOT,OUT

def main(*, manual=False):
    workload=json.loads((ROOT/"workload.json").read_text())
    cases=json.loads((ROOT/"cases.json").read_text())
    episode=list(csv.DictReader((OUT/"episodes.csv").open()))
    expected={(c["id"],m) for c in cases if c["split"]=="locked"
              and c["seed"]%100<workload["locked_base_maps_per_family"].get(c["family"],0)
              for m in ("M37","B437","M91","B491")}
    got={(r["id"],r["method"]) for r in episode if r["split"]=="locked"}
    if expected-got:raise SystemExit(f"Waiting for {len(expected-got)} frozen episodes.")
    dev=[r for r in episode if r["method"]=="M37" and r["split"]=="dev"]
    failures={v:sum(r["success"]=="0" for r in dev if r["variant"]==v) for v in ("barrier","one-table")}
    assert all(sum(r["variant"]==v for r in dev)==10 for v in failures)
    family="S2" if failures["barrier"]>=failures["one-table"] else "S1"
    assert max(failures.values())>0
    decision=ROOT/"revision-decision.json"
    if decision.exists() and "sha" in json.loads(decision.read_text()):return
    cfg=[["fit-revision",family],["--split","revision","--families",family,"--limit","8","--methods",
            "B4:37","M:37","B4:revision","M:revision","--cache-size","192"]]
    plan=ROOT/"revision-job.json";plan.write_text(json.dumps(cfg))
    choice=dict(family=family,development_failures=failures,cases="first 8 reserved base maps, all variants",
                frozen_verified=len(expected),config=cfg)
    decision.write_text(json.dumps(choice,indent=2))
    subprocess.run([sys.executable,"-m","checkpoint.night.runner","--out",str(ROOT/"results"),
                    "--split","revision","--families",family,"--limit","8","--methods","B1","B2","B3","B2-count"],check=True)
    if manual:
        return
    sha=subprocess.check_output([sys.executable,"-m","checkpoint.night.submit",str(plan)],text=True).strip()
    choice["sha"]=sha;decision.write_text(json.dumps(choice,indent=2))
    print(sha,flush=True)

if __name__=="__main__":main()

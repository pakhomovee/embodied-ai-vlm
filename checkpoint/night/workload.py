"""Estimate costs from job 17 only. Write fixed case counts before language confirmation."""
from collections import defaultdict
from pathlib import Path
import gzip
import json
import math

from .settings import ROOT

def main():
    folder=ROOT.parent/"jobs/t4-17/results"
    times=defaultdict(list)
    for f in (folder/"episodes").glob("*.gz"):
        with gzip.open(f) as fp:r=json.load(fp)
        assert r["split"]=="dev"
        times[r["family"]].append((r["seconds"],r["actions"]))
    assert [len(times[f]) for f in ("S0","S1","S2","S3")]==[2,8,4,4]
    measured=json.loads((folder/"night-ledger.json").read_text())["hours"]
    base={f:sum(t for t,_ in vals)/3600 for f,vals in times.items()}
    # Charge development plus controls and uncached profiling, two adapter pairs,
    # 25% margin on episode times, one hour reserved for revision, and job startup.
    overhead=max(0,measured-sum(base.values()))
    dev=1.25*(9*sum(base.values())+3*sum(base[k] for k in ("S0","S1","S2"))+4*(base["S0"]+base["S1"]))+3*overhead
    limits={"S0":50,"S1":20,"S2":20,"S3":20}
    def total():
        return measured+dev+1+1.25*2*sum(base[f]*n for f,n in limits.items())+8*overhead
    if total()>12:limits["S3"]=0
    for fraction in range(99,0,-1):
        if total()<=12:break
        limits.update(S0=math.ceil(50*fraction/100),S1=math.ceil(20*fraction/100),S2=math.ceil(20*fraction/100))
    assert total()<=12
    report=dict(pilot_actual_t4_hours=measured,pilot_by_family={f:dict(episodes=len(v),seconds=sum(t for t,_ in v),
                    actions=sum(n for _,n in v)) for f,v in times.items()},locked_base_maps_per_family=limits,
                    forecast_total_t4_hours_including_revision=total(),development18_estimate=dev)
    (ROOT/"workload.json").write_text(json.dumps(report,indent=2))
    for a in (37,91):
        cfg=[]
        for f,n in limits.items():
            if n:
                cfg.append(["--split","locked","--families",f,"--methods",f"B4:{a}",f"M:{a}","--limit",str(n),"--cache-size","192"])
        (ROOT/f"locked-{a}.json").write_text(json.dumps(cfg,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__":main()

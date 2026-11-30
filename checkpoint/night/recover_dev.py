"""Replace development job 18 when the coordinator returned no archive."""
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    cfg=json.loads((ROOT/"dev-job.json").read_text())
    jobs=[]
    for family in ("S0","S1","S2","S3"):
        for offset in (1,5,9):
            jobs.append([["--split","dev","--methods","B4:37","M:37","--families",family,
                         "--offset",str(offset),"--limit",str(min(4,10-offset)),"--cache-size","192"]])
    for family in ("S0","S1","S2"):
        a=cfg[1].copy();a[a.index("--families")+1:a.index("--limit")]=[family];jobs.append([a])
    jobs.append([cfg[2]])
    log=ROOT/"development-retries.jsonl"
    done=set(json.loads(s)["index"] for s in log.read_text().splitlines()) if log.exists() else set()
    for i,config in enumerate(jobs):
        if i in done:continue
        p=ROOT/"submissions"/f"recover-dev-{i}.json";p.write_text(json.dumps(config))
        sha=subprocess.check_output([sys.executable,"-m","checkpoint.night.submit",str(p)],text=True).strip()
        with log.open("a") as f:print(json.dumps(dict(index=i,sha=sha,config=config)),file=f)
        while sha not in Path("gpu-queue/status.json").read_text():time.sleep(4)
        print(i,sha,flush=True)
if __name__=="__main__":main()

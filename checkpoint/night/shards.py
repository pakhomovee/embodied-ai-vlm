"""Publish bounded T4 jobs in adapter order and record their exact revisions."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent

def main():
    log=ROOT/"submissions.jsonl"
    done={r["label"]:r for r in map(json.loads,log.read_text().splitlines())} if log.exists() else {}
    for adapter in (37,91):
        for args in json.loads((ROOT/f"locked-{adapter}.json").read_text()):
            fam=args[args.index("--families")+1]
            total=int(args[args.index("--limit")+1])
            width={"S0":10,"S1":10,"S2":10,"S3":8}[fam]
            for offset in range(0,total,width):
                label=f"locked-{adapter}-{fam}-{offset}"
                if label in done:continue
                a=list(args)
                a[a.index("--limit")+1]=str(min(width,total-offset))
                a+=["--offset",str(offset)]
                config=ROOT/"submissions"/(label+".json")
                config.parent.mkdir(exist_ok=True)
                config.write_text(json.dumps([a]))
                sha=subprocess.check_output([sys.executable,"-m","checkpoint.night.submit",str(config)],text=True).strip()
                with log.open("a") as f:print(json.dumps(dict(label=label,sha=sha,config=[a])),file=f)
                # Let the coordinator assign the ID before publishing the next revision.
                while sha not in Path("gpu-queue/status.json").read_text():time.sleep(4)
                print(label,sha,flush=True)

if __name__=="__main__":main()

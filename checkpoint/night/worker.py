import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

def main():
    out=Path(os.environ["CRAFTAX_OUTPUT_DIR"]).resolve()
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(Path("checkpoint/night/worker-job.json").read_text())
    begin=perf_counter()
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).strip()
    assert "T4" in gpu
    env=dict(os.environ,JAX_PLATFORMS="cpu",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
    try:
        subprocess.run([sys.executable,"-m","pip","install","craftax==1.7.0","transformers==4.57.6","flax==0.12.12","accelerate"],check=True,env=env)
        for args in cfg:
            if args[0]=="fit-revision":
                subprocess.run([sys.executable,"-m","checkpoint.night.revision","--family",args[1]],env=env,check=True)
                continue
            subprocess.run([sys.executable,"-m","checkpoint.night.runner","--out",str(out/("profile" if "--profile" in args else "episodes")),*args],env=env,check=True)
    finally:
        (out/"night-ledger.json").write_text(json.dumps(dict(gpu=gpu,hours=(perf_counter()-begin)/3600,config=cfg)))


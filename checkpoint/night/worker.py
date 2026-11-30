import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

def main(config=None, *, install=True):
    out=Path(os.environ["CRAFTAX_OUTPUT_DIR"]).resolve()
    out.mkdir(parents=True,exist_ok=True)
    cfg=config if config is not None else json.loads(Path("checkpoint/night/worker-job.json").read_text())
    ledger=out/"night-ledger.json"
    previous_hours=0
    if config is not None and ledger.exists():
        previous=json.loads(ledger.read_text())
        if previous["config"] != cfg:
            raise ValueError("Output directory contains another configuration")
        previous_hours=previous["hours"]
    begin=perf_counter()
    if config is None:
        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).strip()
        assert "T4" in gpu
    else:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Manual evaluation requires CUDA-enabled PyTorch")
        gpu=torch.cuda.get_device_name(torch.cuda.current_device())
        if "T4" not in gpu and "RTX 4090" not in gpu:
            raise RuntimeError(f"Select a T4 or RTX 4090 for manual evaluation, found {gpu}")
        if ledger.exists() and previous["gpu"] != gpu:
            raise RuntimeError(f"Partial shard used {previous['gpu']}, current GPU is {gpu}")
    env=dict(os.environ,JAX_PLATFORMS="cpu",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",TOKENIZERS_PARALLELISM="false")
    try:
        if install:
            subprocess.run([sys.executable,"-m","pip","install","craftax==1.7.0","transformers==4.57.6","flax==0.12.12","accelerate"],check=True,env=env)
        for args in cfg:
            if args[0]=="fit-revision":
                subprocess.run([sys.executable,"-m","checkpoint.night.revision","--family",args[1]],env=env,check=True)
                continue
            subprocess.run([sys.executable,"-m","checkpoint.night.runner","--out",str(out/("profile" if "--profile" in args else "episodes")),*args],env=env,check=True)
    finally:
        temp=ledger.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(gpu=gpu,hours=previous_hours+(perf_counter()-begin)/3600,config=cfg)))
        temp.replace(ledger)


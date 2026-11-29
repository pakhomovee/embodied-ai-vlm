"""Host launcher Python entry point. Starts a subprocess after dependency setup."""

import importlib.metadata as metadata
import os
from pathlib import Path
import subprocess
import sys
import time
import json


def main():
    if "--help" in sys.argv:
        print("t4_smoke.py [--out DIRECTORY] [--resume] [--envs 4|8|16] [--updates N]")
        return
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    )
    if "T4" not in gpu:
        raise SystemExit(f"Expected an NVIDIA T4, found {gpu.strip()}")
    # Keep Colab's compatible CUDA-enabled JAX if present. Craftax and Flax can
    # otherwise upgrade it to a CPU-only or mismatched driver/plugin combination.
    started = time.monotonic()
    jax_version = metadata.version("jax")
    deps = [f"jax[cuda12]=={jax_version}", "craftax==1.7.0", "flax", "optax", "psutil"]
    subprocess.run([sys.executable, "-m", "pip", "install", *deps], check=True)
    env = dict(
        os.environ,
        JAX_PLATFORMS="cuda",
        OPENBLAS_NUM_THREADS="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    root = Path(__file__).resolve().parent
    options = sys.argv[1:]
    if "--out" not in options and os.environ.get("CRAFTAX_OUTPUT_DIR"):
        options = [*options, "--out", os.environ["CRAFTAX_OUTPUT_DIR"]]
    try:
        subprocess.run(
            [sys.executable, "-m", "checkpoint.ppo", *options],
            cwd=root,
            env=env,
            check=True,
        )
    finally:
        print(
            json.dumps(
                {
                    "gpu": gpu.strip(),
                    "T4_process_hours_including_setup": (time.monotonic() - started)
                    / 3600,
                    "RTX_5090_hours": 0,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()

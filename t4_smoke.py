"""Host launcher Python entry point. Starts a subprocess after dependency setup."""
import importlib.metadata as metadata
import os
from pathlib import Path
import subprocess
import sys


def main():
    if "--help" in sys.argv:
        print("t4_smoke.py [--out DIRECTORY] [--resume] [--envs 4|8|16] [--updates N]")
        return
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
    if "T4" not in gpu:
        raise SystemExit(f"Expected an NVIDIA T4, found {gpu.strip()}")
    # Keep Colab's compatible CUDA-enabled JAX if present. Craftax and Flax can
    # otherwise upgrade it to a CPU-only or mismatched driver/plugin combination.
    jax_version = metadata.version("jax")
    deps = [f"jax[cuda12]=={jax_version}", "craftax==1.7.0", "flax", "optax", "psutil"]
    subprocess.run([sys.executable, "-m", "pip", "install", *deps], check=True)
    env = dict(os.environ, JAX_PLATFORMS="cuda", OPENBLAS_NUM_THREADS="1",
               XLA_PYTHON_CLIENT_PREALLOCATE="false")
    root = Path(__file__).resolve().parent
    subprocess.run([sys.executable, "-m", "checkpoint.ppo", *sys.argv[1:]],
                   cwd=root, env=env, check=True)


if __name__ == "__main__":
    main()

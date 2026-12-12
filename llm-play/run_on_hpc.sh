#!/bin/bash
#SBATCH --job-name=llm-play
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0-04:00
#SBATCH --output=runs/slurm-%x.%j.out

# Submit from the project directory on /work after the Ollama image and model are in place (see README.md).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# Ollama 0.11.11 ships CUDA 12 builds that work with the cluster's NVIDIA driver 535.
export OLLAMA_SIF=/work/ullmann4/ollama/ollama-0.11.11.sif
export OLLAMA_MODELS=/work/ullmann4/ollama/models
export OLLAMA_HOST=127.0.0.1:11434
# Requests to the local server must not go through the cluster HTTP proxy.
export no_proxy=127.0.0.1,localhost NO_PROXY=127.0.0.1,localhost

apptainer exec --nv "$OLLAMA_SIF" ollama serve > "runs/ollama-$SLURM_JOB_ID.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT

for _ in $(seq 60); do
    curl -sf http://127.0.0.1:11434/api/version > /dev/null && break
    sleep 2
done
curl -sf http://127.0.0.1:11434/api/tags | grep -q '"qwen3:8b"' || { echo "qwen3:8b is not in $OLLAMA_MODELS" >&2; exit 1; }

# The venv was created on the login node; compute nodes cannot reach pypi.org, so run it directly.
.venv/bin/python play.py

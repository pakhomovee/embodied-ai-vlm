#!/bin/bash
#SBATCH --job-name=ppo-rnn-goal-film
#SBATCH --partition=gpu
#SBATCH --gpus=a100_40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir=/home/ullmann4/ppo-rnn-goal-hpc/ppo-rnn-goal-film
#SBATCH --output=/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-film/logs/slurm-%j.out
set -euo pipefail
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
export PPO_FILM_OUT="/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-film/runs/$SLURM_JOB_ID"
mkdir -p "$PPO_FILM_OUT"
date -Is
nvidia-smi --query-gpu=name,driver_version --format=csv
time .venv/bin/python -u - <<'PY'
import os
from pathlib import Path
import jax
from train import Config, run
print(f'JAX {jax.__version__} devices {jax.devices()}', flush=True)
run(Config(out=Path(os.environ['PPO_FILM_OUT'])))
PY
.venv/bin/python plot.py
date -Is

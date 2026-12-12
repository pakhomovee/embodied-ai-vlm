#!/bin/bash
#SBATCH --job-name=ppo-rnn-goal
#SBATCH --partition=gpu
#SBATCH --gpus=a100_40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --chdir=/home/ullmann4/ppo-rnn-goal-hpc/ppo-rnn-goal
#SBATCH --output=/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal/logs/slurm-%j.out

set -euo pipefail
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLBACKEND=Agg
export PPO_GOAL_RUN_DIR="/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal/runs/$SLURM_JOB_ID"
mkdir -p "$PPO_GOAL_RUN_DIR"

date -Is
nvidia-smi --query-gpu=name,driver_version --format=csv
time .venv/bin/python -u - <<'PY'
import os
from pathlib import Path

import jax

from train import Config, run

print(f"JAX {jax.__version__} devices {jax.devices()}", flush=True)
run(Config(
    source="live",
    out=Path(os.environ["PPO_GOAL_RUN_DIR"]),
    live_rounds=1000,
    max_train_seconds=26 * 60,
    eval_every=1200,
))
PY
date -Is

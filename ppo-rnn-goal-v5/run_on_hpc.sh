#!/bin/bash
#SBATCH --job-name=ppo-rnn-goal-v5
#SBATCH --partition=gpu
#SBATCH --gpus=a100_40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:15:00
#SBATCH --chdir=/home/ullmann4/ppo-rnn-goal-comparison/ppo-rnn-goal-v5
#SBATCH --output=/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-v5/logs/slurm-%j.out
set -euo pipefail
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
date -Is
nvidia-smi --query-gpu=name,driver_version --format=csv
time .venv/bin/python -u train.py
date -Is

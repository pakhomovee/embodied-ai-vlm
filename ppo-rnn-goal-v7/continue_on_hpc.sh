#!/bin/bash
#SBATCH --job-name=ppo-rnn-goal-v7-continue
#SBATCH --partition=gpu
#SBATCH --gpus=a100_40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --chdir=/home/ullmann4/ppo-rnn-goal-v7-snapshot/ppo-rnn-goal-v7
#SBATCH --output=/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-v7/logs/slurm-%j.out
set -euo pipefail
export JAX_PLATFORMS=cuda
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
date -Is
nvidia-smi --query-gpu=name,driver_version --format=csv
time .venv/bin/python -u train_extended.py
date -Is

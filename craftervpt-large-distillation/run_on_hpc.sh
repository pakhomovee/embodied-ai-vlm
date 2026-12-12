#!/bin/bash
#SBATCH --job-name=large-distill
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --chdir=/home/ullmann4/embodied-ai-vlm/craftervpt-large-distillation
#SBATCH --output=/work/ullmann4/embodied-ai-vlm/craftervpt-large-distillation/slurm-%j.out

set -euo pipefail
# After uv sync on the login node, install the rollout backend with:
# uv pip install --python .venv/bin/python 'jax[cuda12]==0.7.1'
export DISTILL_ARTIFACTS="/work/ullmann4/embodied-ai-vlm/craftervpt-large-distillation/runs/${SLURM_JOB_ID}"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2
export MPLBACKEND=Agg
nvidia-smi
.venv/bin/python -u train.py
.venv/bin/python plot_curve.py

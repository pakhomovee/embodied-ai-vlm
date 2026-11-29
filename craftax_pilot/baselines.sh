#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out=${1:-runs/local}
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
python pilot.py train --seed 0 --episodes 100 --steps 48 --out "$out/train"
python pilot.py teacher --seed 1000 --episodes 20 --steps 48 --frames --out "$out/teacher"
python pilot.py random --seed 1000 --episodes 20 --steps 48 --out "$out/random"
python pilot.py rgb --weights "$out/train/rgb_weights.npy" --seed 1000 --episodes 20 --steps 48 --frames --out "$out/rgb"
python pilot.py rgb-subgoal --weights "$out/train/subgoal_weights.npy" --seed 1000 --episodes 20 --steps 48 --out "$out/subgoal"

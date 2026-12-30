#!/usr/bin/env bash
# Only offline checks. A private /dev excludes the graphics and CUDA devices.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=none
export VK_DRIVER_FILES=/dev/null VK_ICD_FILENAMES=/dev/null
unset SO101_RENDER_DEVICE
exec bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --tmpfs /dev/shm --remount-ro /dev \
    --bind "$RUN_DATA/reports" "$RUN_DATA/reports" --die-with-parent -- "$D1_PY" "$@"

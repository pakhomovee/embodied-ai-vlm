#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
export CUDA_VISIBLE_DEVICES="" VK_ICD_FILENAMES=/dev/null VK_DRIVER_FILES=/dev/null
unset SO101_RENDER_DEVICE
exec "$D1_PY" -u -m scripts.relabel

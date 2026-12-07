#!/usr/bin/env bash
# Usage: [PORT=8000] [GPU_UTIL=0.95] [MAX_LEN=40960] [MAX_IMAGES=128] scripts/serve_vllm.sh MODEL_DIR SERVED_NAME [extra vllm args...]
set -euo pipefail
model_dir=$1
name=$2
shift 2
# FlashInfer compiles its kernels with the local CUDA toolkit on first start (cached afterwards).
export CUDA_HOME=/usr/local/cuda-13.0
export PATH=/data/envs/vllm/bin:$CUDA_HOME/bin:$PATH
exec /data/envs/vllm/bin/vllm serve "$model_dir" \
  --served-model-name "$name" \
  --host 127.0.0.1 --port "${PORT:-8000}" \
  --max-model-len "${MAX_LEN:-40960}" \
  --enable-prefix-caching \
  --limit-mm-per-prompt "{\"image\": ${MAX_IMAGES:-128}}" \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization "${GPU_UTIL:-0.95}" \
  "$@"

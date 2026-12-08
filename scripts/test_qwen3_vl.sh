#!/usr/bin/env bash
# Measure Qwen3-VL-8B-Thinking on Craftax: one vLLM server per GPU; GPUs 0-2 play with the 1,024-token thinking budget
# (profile qwen3_vl, 3 games each), GPU 3 with an 8,192-token cap and no forcing (profile qwen3_vl_8k, 2 games).
# Runs: runs/PREFIX-cap1024-g{0,1,2}, runs/PREFIX-cap8192. Summarize with scripts/thinking_stats.py.
# Usage: scripts/test_qwen3_vl.sh PREFIX [MAX_STEPS=60]
set -euo pipefail
cd "$(dirname "$0")/.."
PREFIX=$1
STEPS=${2:-60}
mkdir -p /data/logs
for g in 0 1 2 3; do
  tmux new-session -d -s "qvl$g" "CUDA_VISIBLE_DEVICES=$g PORT=$((8010 + g)) scripts/serve_qwen3_vl.sh 2>&1 | tee /data/logs/$PREFIX-vllm$g.log"
done
for g in 0 1 2 3; do
  until curl -sf "http://127.0.0.1:$((8010 + g))/v1/models" > /dev/null; do
    tmux has-session -t "qvl$g" 2> /dev/null || { echo "vLLM on GPU $g exited; see /data/logs/$PREFIX-vllm$g.log"; exit 1; }
    sleep 10
  done
done
echo "servers up"
play() {  # session endpoint_port profile seeds run
  tmux new-session -d -s "$1" "/data/envs/harness/bin/python -m craftax_rl.play --endpoint http://127.0.0.1:$2/v1 \
    --model qwen3-vl-8b-thinking --profile $3 --seeds $4 --concurrency 3 --max-steps $STEPS --run $5 2>&1 \
    | grep --line-buffered -v 'CUDA-enabled jaxlib' | tee /data/logs/$5.log"
}
play qvlplay0 8010 qwen3_vl 0-2 "$PREFIX-cap1024-g0"
play qvlplay1 8011 qwen3_vl 3-5 "$PREFIX-cap1024-g1"
play qvlplay2 8012 qwen3_vl 6-8 "$PREFIX-cap1024-g2"
play qvlplay3 8013 qwen3_vl_8k 0-1 "$PREFIX-cap8192"
echo "games started: tmux qvlplay0-3, logs /data/logs/$PREFIX-*.log"

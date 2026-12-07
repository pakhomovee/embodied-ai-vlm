#!/bin/bash
# Start an RL run in tmux: one engine server per engine GPU, the trainer on the trainer GPUs, and the rollout manager.
# Usage: scripts/launch_rl.sh RUN [ENGINE_GPUS=0,1] [TRAINER_GPUS=2,3] [extra trainer args...]
# Extra rollout args go in ROLLOUT_ARGS, e.g. ROLLOUT_ARGS="--max-steps 20".
# Stop with: tmux kill-session -t rollout; tmux kill-session -t trainer; tmux kill-session -t eng0 (eng1, ...)
set -e
RUN=$1
ENGINE_GPUS=${2:-0,1}
TRAINER_GPUS=${3:-2,3}
shift 3 || true
cd /data/craftax-rl
mkdir -p /data/logs
export TRITON_DEFAULT_FP_FUSION=1
endpoints=""
i=0
for g in ${ENGINE_GPUS//,/ }; do
  port=$((8100 + i))
  tmux new-session -d -s "eng$g" "CUDA_VISIBLE_DEVICES=$g /data/envs/rl/bin/python -m craftax_rl.engine_server --port $port 2>&1 | tee -a /data/logs/$RUN-eng$g.log"
  endpoints="$endpoints,http://127.0.0.1:$port/v1"
  i=$((i + 1))
done
endpoints=${endpoints#,}
for e in ${endpoints//,/ }; do
  until curl -sf "$e/models" > /dev/null; do sleep 5; done
done
echo "engines up: $endpoints"
tmux new-session -d -s trainer "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/envs/rl/bin/python -m craftax_rl.train --run $RUN --gpus $TRAINER_GPUS --endpoints $endpoints $* 2>&1 | tee -a /data/logs/$RUN-train.log"
tmux new-session -d -s rollout "/data/envs/harness/bin/python -m craftax_rl.rollout --run $RUN --endpoints $endpoints $ROLLOUT_ARGS 2>&1 | grep --line-buffered -v 'CUDA-enabled jaxlib' | tee -a /data/logs/$RUN-rollout.log"
echo "started: trainer (GPUs $TRAINER_GPUS), rollout; logs in /data/logs/$RUN-*.log"

#!/bin/bash
# Start a Qwen3-VL streaming RL run in tmux: one engine server per engine GPU (sessions beyond what fits are parked
# in CPU RAM by the engine), the reward stage, the streaming trainer on one GPU, and the streaming rollout manager.
# Usage: scripts/launch_vl.sh RUN [ENGINE_GPUS=0,1,2] [TRAINER_GPU=3] [extra trainer args...]
# Extra rollout args go in ROLLOUT_ARGS (e.g. "--slots 8 --max-steps 40"); engine args in ENGINE_ARGS.
# SKIP_ENGINES=1 uses engines already running on those GPUs (ports 8100...).
# Stop with: tmux kill-session -t vlrollout; ... -t vltrainer; ... -t vlreward; ... -t vleng0 (vleng1, ...)
set -e
RUN=$1
ENGINE_GPUS=${2:-0,1,2}
TRAINER_GPU=${3:-3}
shift 3 || true
MODEL=/data/models/Qwen3-VL-8B-Thinking
cd /data/craftax-rl
mkdir -p /data/logs
export TRITON_DEFAULT_FP_FUSION=1
endpoints=""
i=0
for g in ${ENGINE_GPUS//,/ }; do
  port=$((8100 + i))
  [ "${SKIP_ENGINES:-0}" = 1 ] || tmux new-session -d -s "vleng$g" "CUDA_VISIBLE_DEVICES=$g /data/envs/rl/bin/python -m craftax_rl.engine_server --model $MODEL --name qwen3-vl-8b-engine --window-rounds 30 --window-tokens 40960 --max-round-tokens 8800 --max-games 16 --port $port $ENGINE_ARGS 2>&1 | tee -a /data/logs/$RUN-eng$g.log"
  endpoints="$endpoints,http://127.0.0.1:$port/v1"
  i=$((i + 1))
done
endpoints=${endpoints#,}
for e in ${endpoints//,/ }; do
  until curl -sf "$e/models" > /dev/null; do sleep 5; done
done
echo "engines up: $endpoints"
# Rewards of every block (craftax_rl.reward_stage); the trainer waits for them.
tmux new-session -d -s vlreward "JAX_PLATFORMS=cpu /data/envs/harness/bin/python -m craftax_rl.reward_stage --run $RUN 2>&1 | grep --line-buffered -v 'CUDA-enabled jaxlib' | tee -a /data/logs/$RUN-reward.log"
# MALLOC_MMAP_THRESHOLD_: allocations of 1 MB and more get their own mappings, returned to the system when freed
# (glibc's adaptive threshold otherwise moves large carry tensors to the heap, where freed memory piles up).
tmux new-session -d -s vltrainer "OMP_NUM_THREADS=${TRAINER_CPU_THREADS:-8} MKL_NUM_THREADS=${TRAINER_CPU_THREADS:-8} MALLOC_MMAP_THRESHOLD_=1048576 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /data/envs/rl/bin/python -m craftax_rl.train_vl --run $RUN --gpu $TRAINER_GPU --endpoints $endpoints $* 2>&1 | grep --line-buffered -v FP_FUSION | tee -a /data/logs/$RUN-train.log"
# On resume, games must not start before the engines serve the checkpoint's weights: rounds sampled by the base model
# would be trained as if they came from the checkpoint.
index=checkpoints/$RUN/latest/index.json
if [ -f "$index" ]; then
  want=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['version'])" "$index")
  echo "waiting for the engines to serve checkpoint v$want"
  for e in ${endpoints//,/ }; do
    until [ "$(curl -sf "$e/models" | python3 -c "import json,sys; print(json.load(sys.stdin)['data'][0]['version'])" 2>/dev/null || echo -1)" -eq "$want" ]; do sleep 5; done
  done
fi
tmux new-session -d -s vlrollout "/data/envs/harness/bin/python -m craftax_rl.rollout_stream --run $RUN --endpoints $endpoints $ROLLOUT_ARGS 2>&1 | grep --line-buffered -v 'CUDA-enabled jaxlib' | tee -a /data/logs/$RUN-rollout.log"
echo "started: reward stage, trainer (GPU $TRAINER_GPU), rollout; logs in /data/logs/$RUN-*.log"

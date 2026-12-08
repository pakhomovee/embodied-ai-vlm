#!/bin/bash
# Switch on the DeepSeek thinking reward for a running streaming run once the DeepSeek key exists: start the annotator
# (tmux vlannot), then mark every N-th new game (runs/RUN/annotate.json). The run itself keeps going.
# Usage: scripts/enable_thinking_reward.sh RUN [EVERY=4]
RUN=$1
EVERY=${2:-4}
KEY=$HOME/.credentials/deepseek.key
cd /data/craftax-rl
until [ -s "$KEY" ]; do sleep 30; done
echo "$(date +%T) key found; starting the annotator for $RUN"
tmux new-session -d -s vlannot "/data/envs/harness/bin/python -m craftax_rl.annotate_vl --run $RUN 2>&1 | grep --line-buffered -v 'CUDA-enabled jaxlib' | tee -a /data/logs/$RUN-annotate.log"
sleep 10
tmux has-session -t vlannot 2>/dev/null || { echo "annotator failed to start; see /data/logs/$RUN-annotate.log"; exit 1; }
echo "{\"every\": $EVERY}" > runs/$RUN/annotate.json
echo "$(date +%T) every ${EVERY}th new game of $RUN gets the thinking reward"

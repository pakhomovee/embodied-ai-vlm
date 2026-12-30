#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source env.sh
require_run_enabled
[[ $# -eq 1 && "$1" =~ ^[0-9]+$ ]] || { echo "Usage: $0 ROUND" >&2; exit 2; }
round=$((10#$1))
# The lock survives evaluator re-execs and prevents duplicate writers on resume.
exec 8>>"$RUN_DATA/logs/eval-$round.lock"
flock 8
require_run_enabled
(
cd ..
source env.sh
export D1_SIM="$HOME/Documents/ChatGPT/embodied AI project/ta-visual-alignment"
export D1_COMMIT=256cc90f64cde6bc86ef34b2b0f1ac2162949dc4
test "$(git -C "$D1_SIM" rev-parse HEAD)" = "$D1_COMMIT"
git -C "$D1_SIM" diff --quiet HEAD -- src configs assets scripts console
export PYTHONPATH="$D1_SIM/src:$D1_SIM:$W/extra:$W/servo-study/test-deps"
export MT06_DEVICE=cpu
unset SO101_ALIGNMENT SO101_FORK_REPLAY SO101_CONSOLE SO101_CPU_MESH SO101_GROUP_CAPTURE
exec "$PP" -u "$RUN_CODE/scripts/validate_physical.py" "$round"
)
"$D1_PY" -m scripts.results

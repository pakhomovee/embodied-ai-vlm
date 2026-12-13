#!/usr/bin/env bash
# Run from the project root using the existing GPU VM training environment.
set -euo pipefail
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python_bin=${PYTHON_BIN:-.venv/bin/python}
data=${BC_DATA:-dataset/lerobot-v3-bc-v1}
tag=${RUN_TAG:-chunk-bc-v1-s42}
case "${1:-both}" in
  both) tasks=(lift stack) ;;
  lift|stack) tasks=("$1") ;;
  *) echo "Use bash scripts/run_chunk_bc.sh [lift|stack|both]" >&2; exit 2 ;;
esac
"$python_bin" - "$data" "${tasks[@]}" <<'PY'
import sys
from so101.data.lerobot_download import verify_bc_release

try:
    count = verify_bc_release(sys.argv[1], sys.argv[2:])
except (OSError, ValueError) as error:
    raise SystemExit(f"{error}. Run scripts/download_sim_demos.py to refresh the BC data.") from error
print(f"Verified {count} local LeRobot files", flush=True)

import torch
if not torch.cuda.is_available():
    raise SystemExit("Training requires the CUDA environment on the GPU VM")
print(torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, flush=True)
PY
for task in "${tasks[@]}"; do
  run="runs/$task-$tag"
  "$python_bin" -u scripts/train_bc.py --task "$task" --device cuda --seed 42 \
    --data "$data/sim/$task" --output "$run" \
    bc.architecture=chunk bc.epochs=20 bc.evaluation_interval=5 \
    bc.evaluation_seed_start=600000 bc.evaluation_episodes=20 \
    bc.batch_size="${BC_BATCH_SIZE:-32}" bc.workers="${BC_WORKERS:-2}"
  "$python_bin" scripts/evaluate_policy.py --device cuda --checkpoint "$run/best.pt" \
    --episodes 100 --seed-start 610000 --output "$run/development.json"
done

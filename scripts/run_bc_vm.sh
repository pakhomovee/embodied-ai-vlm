#!/usr/bin/env bash
# Run the v2 reproducibility checks, A1 and A2 on one GPU. Re-run to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
python_bin=${PYTHON_BIN:-.venv/bin/python}
study=${STUDY:-runs/bc-v3}
data=${BC_DATA:-dataset/lerobot-v3-bc-v1}
baselines=${BC_BASELINES:-runs}
tasks=(lift stack)
flags=(--study "$study" --data "$data")
dry=false

# Non-study commands (tests, comparisons and dashboard) are cheap to repeat.
invoke() {
  if "$dry"; then
    printf '%q ' "$@"
    printf '\n'
  else
    "$@"
  fi
}

export_study() {
  invoke "$python_bin" scripts/plot_training.py "$baselines"/{lift,stack}-chunk-bc-v1-s42 "$study" \
    --output "$study/dashboard.html" --export "$study/results.zip"
}

if [[ $# == 1 && $1 == --export-only ]]; then
  # Standalone exports can run while the GPU process writes other files.
  export_study
  exit
elif [[ $# == 1 && $1 == --dry-run ]]; then
  flags+=(--dry-run)
  dry=true
elif [[ $# != 0 ]]; then
  echo "Usage: bash scripts/run_bc_vm.sh [--dry-run | --export-only]" >&2
  exit 2
fi

stage() {
  "$python_bin" scripts/run_bc_study.py "$@" "${flags[@]}"
}

check_vm() {
  printf '\nStarting BC study at %s on revision %s\n' "$(date -u)" "$(git rev-parse HEAD)"
  for task in "${tasks[@]}"; do
    for file in best.pt dataset.json; do
      path="$baselines/$task-chunk-bc-v1-s42/$file"
      [[ -s "$path" ]] || { echo "Missing $path. Set BC_BASELINES to the original runs directory." >&2; exit 1; }
    done
  done
  nvidia-smi
  "$python_bin" - <<'PY'
import cv2, duckdb, sapien, torch, torchrl, torchvision
from so101.trainer.runtime import runtime_info
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Set PYTHON_BIN to the VM's training interpreter.")
x = torch.rand((64, 64), device="cuda", requires_grad=True)
(x @ x).mean().backward()
torch.cuda.synchronize()
print(runtime_info("cuda"))
PY

  # A fully staged VM can run without S3 credentials or network access.
  if ! "$python_bin" - "$data" <<'PY'
import sys
from so101.data.lerobot_download import verify_bc_release
try:
    print("Verified", verify_bc_release(sys.argv[1], ("lift", "stack")), "local files")
except (OSError, ValueError) as error:
    print(f"Staging pinned LeRobot data from S3 ({error})")
    sys.exit(1)
PY
  then
    if "$python_bin" -c 'import boto3' 2>/dev/null; then
      "$python_bin" scripts/download_sim_demos.py --output "$data"
    else
      uv run --no-project --python 3.12 --with boto3 --with hydra-core python scripts/download_sim_demos.py --output "$data"
    fi
  fi
}

run_pipeline() {
  if ! "$dry"; then
    check_vm
  fi
  echo "Checking simulator, scoring and one-demo learning"
  invoke "$python_bin" -m unittest discover -s tests -v
  stage preflight
  for task in "${tasks[@]}"; do
    checkpoint="$baselines/$task-chunk-bc-v1-s42/best.pt"
    folder="$study/$task-$task-chunk-bc-v1-s42-best-base"
    echo "Checking $task baseline, CPU and CUDA replay, physics and execution horizons"
    for step in diagnose replay execution; do
      stage "$step" --task "$task" --checkpoint "$checkpoint"
    done
    invoke "$python_bin" scripts/compare_bc.py "$folder"/execution-{5,3,1,ensemble}.json \
      --output "$folder/execution-comparison.json"
  done

  echo "Training Lift A1, Lift A2, Stack A1 and Stack A2 sequentially"
  stage actions --mode 5 --train-seeds 42
  for task in "${tasks[@]}"; do
    original="$baselines/$task-chunk-bc-v1-s42/development.json"
    for variant in A1 A2; do
      run="$study/$task-$variant-5-s42-base"
      for role in pickup task; do
        stage development --task "$task" --checkpoint "$run/best_$role.pt"
      done
    done
    for report in development-pickup development; do
      reports=("$study/$task-A1-5-s42-base/$report.json" "$study/$task-A2-5-s42-base/$report.json")
      if [[ -s "$original" ]]; then
        reports=("$original" "${reports[@]}")
      fi
      invoke "$python_bin" scripts/compare_bc.py "${reports[@]}" --output "$study/$task-$report-comparison.json"
    done
  done
  export_study
}

if "$dry"; then
  run_pipeline
  echo "Preview complete. No jobs were launched."
else
  mkdir -p "$study"
  if command -v flock >/dev/null; then
    exec 9>"$study/vm.lock"
    flock -n 9 || { echo "Another VM run is using $study" >&2; exit 1; }
  fi
  run_pipeline 2>&1 | tee -a "$study/vm.log"
  echo "BC pipeline complete. Share $study/results.zip or open $study/dashboard.html"
fi

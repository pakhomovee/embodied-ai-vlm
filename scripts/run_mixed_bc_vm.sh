#!/usr/bin/env bash
# One GPU. Repeat the same command to resume, or set STUDY for a new independent study.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
python_bin=${PYTHON_BIN:-.venv/bin/python}
study=${STUDY:-runs/bc-mixed-v1}
args=(--study "$study" --data "${BC_DATA:-dataset/lerobot-v3-bc-v1}"
      --real-data "${REAL_BC_DATA:-dataset/lerobot-v3-real-bc-v1}")

export_study() {
  "$python_bin" scripts/plot_training.py "$study" --output "$study/dashboard.html" --export "$study/results.zip"
}

if [[ $# == 1 && $1 == --export-only ]]; then
  export_study
  exit
fi
for flag in "$@"; do
  case "$flag" in
    --dry-run|--help|-h) exec "$python_bin" -m scripts.run_mixed_bc "${args[@]}" "$@" ;;
  esac
done
mkdir -p "$study"
if command -v flock >/dev/null; then
  exec 9>"$study/vm.lock"
  flock -n 9 || { echo "Another study is using $study" >&2; exit 1; }
fi
{
  echo "Starting mixed BC on $(git rev-parse HEAD) at $(date -u)"
  command -v ffmpeg
  "$python_bin" -m scripts.run_mixed_bc "${args[@]}" "$@"
  export_study
  echo "Open $study/dashboard.html or share $study/results.zip"
} 2>&1 | tee -a "$study/vm.log"

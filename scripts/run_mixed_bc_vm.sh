#!/usr/bin/env bash
# One GPU. Repeat the same command to resume. D0–D4 use their own study root.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
python_bin=${PYTHON_BIN:-.venv/bin/python}
args=(--data "${BC_DATA:-dataset/lerobot-v3-bc-v1}")
demo=false
segments=false
export_only=false
for flag in "$@"; do
  case "$flag" in
    --demo-study) demo=true ;;
    --segment-study) segments=true ;;
    --export-only) export_only=true ;;
    --study|--study=*) echo "Set SEGMENT_STUDY, DEMO_STUDY or STUDY for the output directory." >&2; exit 2 ;;
  esac
done
if "$segments"; then
  study=${SEGMENT_STUDY:-runs/bc-segments-v1}
  args+=(--archive "${STACK_ARCHIVE:-dataset/lerobot-v3}")
elif "$demo"; then
  # Never inherit STUDY from the current mixed-domain experiment.
  study=${DEMO_STUDY:-runs/bc-demos-v2}
else
  study=${STUDY:-runs/bc-mixed-v1}
  args+=(--real-data "${REAL_BC_DATA:-dataset/lerobot-v3-real-bc-v1}")
fi
args+=(--study "$study")

export_study() {
  "$python_bin" scripts/plot_training.py "$study" --output "$study/dashboard.html" --export "$study/results.zip"
}

if "$export_only"; then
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
  echo "Starting BC in $study on $(git rev-parse HEAD) at $(date -u)"
  command -v ffmpeg
  "$python_bin" -m scripts.run_mixed_bc "${args[@]}" "$@"
  export_study
  echo "Open $study/dashboard.html or share $study/results.zip"
} 2>&1 | tee -a "$study/vm.log"

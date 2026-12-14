#!/usr/bin/env bash
# Bootstrap H0 without modifying any other project's training environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/src" PYTHONUNBUFFERED=1
export UV_PROJECT_ENVIRONMENT="$PWD/scripts/h0/.venv"
unset VIRTUAL_ENV
for flag in "$@"; do
  case "$flag" in
    --help|-h|--dry-run) exec python3 -m scripts.run_h0 "$@" ;;
    --smoke) : "${H0_STUDY:=runs/bc-h0-smoke-v2}" ;;
    --study|--study=*) echo 'Use H0_STUDY for the output directory.' >&2; exit 2 ;;
  esac
done
export H0_STUDY="${H0_STUDY:-runs/bc-h0-v2}"
mkdir -p "$H0_STUDY"
{
  echo "Starting H0 on $(git rev-parse HEAD) at $(date -u)"
  # Match scripts/h0/uv.lock even when the VM sets a different default index.
  uv sync --locked --project scripts/h0 --python 3.12 --default-index https://pypi.org/simple
  "$UV_PROJECT_ENVIRONMENT/bin/python" -m scripts.run_h0 "$@"
} 2>&1 | tee -a "$H0_STUDY/vm.log"

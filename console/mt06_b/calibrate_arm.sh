#!/usr/bin/env bash
# Manual is read-only. --auto opens the home TA console after board setup.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
umask 077
# Keep checker detection on CPU across camera and console threads.
export OPENCV_OPENCL_RUNTIME=disabled
case "${1:-}" in
    --ta)
        shift
        py="${SO101_PYTHON:-python3}"
        exec "$py" -u "$here/ta_arm.py" "$@" ;;
    --home) shift ;;
esac
cd "$here/../.."
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
py="${SO101_PYTHON:-.venv/bin/python}"
for arg in "$@"; do
    if [[ "$arg" == --wide-front || "$arg" == --export-station || "$arg" == --pipeline || "$arg" == --position || "$arg" == --position-limits || "$arg" == --auto || "$arg" == --simulate || "$arg" == --rest || "$arg" == --rest=* ]]; then
        py="${SO101_PYTHON:-${MT01_PYTHON:-}}"
        if [[ -z "$py" ]]; then
            py=runs/.mt01-console/python/cpython-3.12-macos-aarch64-none/bin/python3
            if [[ -x "$py" ]]; then
                export PYTHONPATH="$PYTHONPATH:$PWD/scripts/h0/.venv/lib/python3.12/site-packages"
            else
                py=scripts/h0/.venv/bin/python
            fi
        fi
    fi
done
exec "$py" -u -m console.mt06_b.home_arm "$@"

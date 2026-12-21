#!/usr/bin/env bash
# Camera-only workflow. No robot console, serial devices or policy process.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
if [[ -n "${SO101_PYTHON:-}" ]]; then
    python_bin="$SO101_PYTHON"
elif [[ -x "$here/../../.venv/bin/python" ]]; then
    python_bin="$here/../../.venv/bin/python"
elif [[ -x "$here/../robot_console/.venv/bin/python" ]]; then
    python_bin="$here/../robot_console/.venv/bin/python"
else
    python_bin=python3
fi
if ! "$python_bin" -c 'import cv2, numpy' 2>/dev/null; then
    echo "Install NumPy and OpenCV in the camera environment or set SO101_PYTHON to its Python executable." >&2
    exit 1
fi
exec "$python_bin" -u "$here/stationary.py" "$@"

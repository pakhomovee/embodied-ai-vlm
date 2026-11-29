#!/usr/bin/env bash
# Run from a fresh checkout. All installed packages live in the project.
set -eu
cd "$(dirname "$0")"
if command -v python3.12 >/dev/null; then
    interpreter=python3.12
else
    interpreter=python3
fi
"$interpreter" -m venv .venv
mkdir -p .runtime/tmp
export TMPDIR="$PWD/.runtime/tmp"
.venv/bin/python -m pip install --no-cache-dir -r craftax_pilot/requirements.txt
.venv/bin/python -m pip check

#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src:$PWD"
py=${MT01_PYTHON:-runs/.mt01-console/python/cpython-3.12-macos-aarch64-none/bin/python3}
if [ -x "$py" ]; then
    export PYTHONPATH="$PYTHONPATH:$PWD/scripts/h0/.venv/lib/python3.12/site-packages"
else
    py=scripts/h0/.venv/bin/python
fi
exec "$py" -u -m scripts.home_cpu_console "$@"

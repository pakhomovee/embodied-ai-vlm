#!/bin/zsh
set -e
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
python=runs/home-arm-python/cpython-3.12-macos-aarch64-none/bin/python3
[[ -x $python ]] || python=scripts/h0/.venv/bin/python
exec "$python" -u arm-ta-interface/run.py "$@"

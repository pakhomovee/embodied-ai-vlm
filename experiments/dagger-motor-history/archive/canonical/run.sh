#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
require_run_enabled
exec systemd-inhibit --what=idle:sleep --who="SO101 training" --why="Running the local DAgger job on the RTX 4090" --mode=block "$D1_PY" -u -m scripts.overnight

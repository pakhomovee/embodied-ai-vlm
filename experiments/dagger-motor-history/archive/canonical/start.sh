#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
require_run_enabled
exec systemd-run --user --unit=so101-dagger3-capped-expert-r9 --collect \
    --description="Single-actor DAgger from round 9, original expert and uncapped student" \
    --working-directory="$PWD" --property=Type=exec \
    --property="StandardOutput=append:$RUN_DATA/logs/runner.log" \
    --property=StandardError=inherit "$PWD/run.sh"

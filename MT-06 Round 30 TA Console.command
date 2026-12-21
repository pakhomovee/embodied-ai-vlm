#!/bin/sh
# --simulate uses SAPIEN only. No live cameras or follower.
set -eu
cd "$(dirname "$0")"
export MT06_ROUND=30
extra=
case "${1-}" in
    --finish-close|--grasp-and-lift) extra=$1; shift ;;
esac
case "$#:${1-}" in
    0:) mode=--run ;;
    1:--check) mode=--check ;;
    1:--simulate)
        export PYTHONPATH="$PWD/src:$PWD"
        case "$extra" in
            --grasp-and-lift) variant=assist ;;
            --finish-close) variant=finish ;;
            *) variant=baseline ;;
        esac
        exec scripts/h0/.venv/bin/python -u -m scripts.mt06_grasp_sim --modes "$variant" ;;
    *) echo "Usage: $0 [--finish-close | --grasp-and-lift] [--check | --simulate]" >&2; exit 2 ;;
esac
exec "./MT-01 Home Lift.command" "$mode" --ta --corrected --mt06 $extra

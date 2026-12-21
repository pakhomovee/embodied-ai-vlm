#!/bin/sh
# Open the course GUI. Only the recorded Lift check runs a headless operation.
set -eu
cd "$(dirname "$0")"

usage() {
    echo "Usage: $0 [--simulate | --check | --help]"
    echo "  No option    Open the TA console for the Linux lab, with MT-01 selected."
    echo "  --simulate   Open the same GUI with recorded Lift video and virtual arms."
    echo "  --check      Check MT-01 on recorded Lift inputs and exit."
    echo "Set MT01_PYTHON to select a Python 3.12 interpreter."
}

if [ "$#" -gt 1 ]; then
    usage >&2
    exit 2
fi
case "${1:-}" in
    "")         set -- ;;
    --simulate) set -- --simulate ;;
    --check)    set -- --simulate --headless --task lift --operation check ;;
    -h|--help)  usage; exit 0 ;;
    *)          usage >&2; exit 2 ;;
esac

py=${MT01_PYTHON:-}
if [ -z "$py" ]; then
    if [ "$(uname -s)" = Darwin ] && [ -x runs/.mt01-console/venv/bin/python ]; then
        py=runs/.mt01-console/venv/bin/python
    elif command -v python >/dev/null 2>&1; then
        py=python
    else
        py=python3
    fi
fi

export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [ "$#" -eq 0 ] && [ "$(uname -s)" = Darwin ]; then
    echo "The TA console uses Linux camera devices. Use --simulate for recorded Lift on macOS."
fi
exec "$py" guidance/track1_robot_console/scripts/robot_console.py \
    scripts/mt01_course_policy.py --no-normalized --log-dir "$PWD/runs/console-v2" "$@"

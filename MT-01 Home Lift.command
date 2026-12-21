#!/bin/sh
# One home_right arm on macOS. A double-click only checks live inputs.
set -eu
cd "$(dirname "$0")"
umask 077
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"

usage() {
    echo "Usage: $0 [--check | --run] [--ta [--corrected [--chunk-21 | --mt06]]]"
    echo "  --check  Read the home arm and both cameras, preview MT-01, then exit (default)."
    echo "  --run    Open the local hold-to-run panel. Powered tests leave reduced motor limits in RAM."
    echo "  --ta     Use the Track 1 console with Mac cameras and calibrated home_right Lift Reset."
    echo "           --check --ta checks readiness only. --run --ta opens the live TA GUI."
    echo "  --corrected  Experimental home MT-01 Lift pan and wrist alignment, with cached vision."
    echo "               Keeps standard TA timing. Table clearance remains unverified."
    echo "  --chunk-21   This session only. Execute 21 Lift actions, sampling history five commands apart."
    echo "  --mt06       Select MT-06 for this session, using its five-action ensemble."
    echo "  --grasp-and-lift  Experimental home Lift only. Use with MT-06 round 30."
}

if [ "$#" -ge 2 ] && [ "$2" = "--ta" ]; then
    case "$1" in
        --check|--run) ;;
        *) usage >&2; exit 2 ;;
    esac
    if [ "$#" -eq 6 ] && [ "$3" = "--corrected" ] && [ "$4" = "--mt06" ] && [ "$5" = "--save" ] && [ "$6" = "--until-stopped" ]; then
        set -- "$1" "$3" "$4" "$5" "$6"
    elif [ "$#" -eq 5 ] && [ "$3" = "--corrected" ] && [ "$4" = "--mt06" ]; then
        case "$5" in
            --finish-close|--grasp-and-lift|--until-stopped|--save) set -- "$1" "$3" "$4" "$5" ;;
            *) usage >&2; exit 2 ;;
        esac
    elif [ "$#" -eq 4 ] && [ "$3" = "--corrected" ]; then
        case "$4" in
            --chunk-21|--mt06) set -- "$1" "$3" "$4" ;;
            *) usage >&2; exit 2 ;;
        esac
    elif [ "$#" -eq 3 ] && [ "$3" = "--corrected" ]; then
        set -- "$1" "$3"
    elif [ "$#" -eq 2 ]; then
        set -- "$1"
    else
        usage >&2
        exit 2
    fi
    # Use the console's Tk interpreter with the home dependencies. The recorded
    # demo's PyAV brings a conflicting copy of FFmpeg into the OpenCV process.
    py=${MT01_PYTHON:-}
    if [ -z "$py" ]; then
        py=runs/.mt01-console/python/cpython-3.12-macos-aarch64-none/bin/python3
        if [ -x "$py" ]; then
            export PYTHONPATH="$PYTHONPATH:$PWD/scripts/h0/.venv/lib/python3.12/site-packages"
        else
            py=scripts/h0/.venv/bin/python
        fi
    fi
    exec "$py" -u -m scripts.mt01_home_ta "$@"
fi
if [ "$#" -gt 1 ]; then
    usage >&2
    exit 2
fi
case "${1:---check}" in
    --check)
        echo "Read-only MT-01 check. No motor writes."
        set -- --check-only
        ;;
    --run)
        echo "Physical Reset and Lift. Use only after the elbow tracks under load."
        echo "This home test leaves reduced speed and torque limits in RAM. Switching to --ta will not clear them."
        echo "Use a hands-free catch clear of the path. Stay clear and keep the cutoff ready."
        echo "After startup, release the button to request a hold. Faults can cut torque immediately."
        set --
        ;;
    --help|-h) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

mkdir -p runs/console-v2
session=$(mktemp -d "$PWD/runs/console-v2/home-lift-XXXXXX")
echo "Session log $session/report.json"
exec scripts/h0/.venv/bin/python -u -m scripts.try_home_lift \
    --full --fitted --out "$session/report.json" "$@"

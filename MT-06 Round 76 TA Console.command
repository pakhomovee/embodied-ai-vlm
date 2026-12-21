#!/bin/sh
set -eu
cd "$(dirname "$0")"
mode=--run
save=
timer=
for arg in "$@"; do
    case "$arg" in
        --check) mode=--check ;;
        --save) save=--save ;;
        --until-stopped) timer=--until-stopped ;;
        *) echo "Usage: $0 [--check | [--save] [--until-stopped]]" >&2; exit 2 ;;
    esac
done
export MT06_ROUND=76
exec "./MT-01 Home Lift.command" "$mode" --ta --corrected --mt06 $save $timer

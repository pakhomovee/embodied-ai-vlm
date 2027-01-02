#!/bin/zsh
set -e
cd "${0:A:h}"
exec "./Home Arm TA.command" --degrees --record --policy "$PWD/arm-ta-interface/home_wall.py" "$@"

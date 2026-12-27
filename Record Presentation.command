#!/bin/zsh
set -e
cd "${0:A:h}"
exec "./Home Arm TA.command" --luca --record "$@"

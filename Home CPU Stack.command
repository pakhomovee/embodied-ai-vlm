#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec "./Home CPU Lift.command" --task stack "$@"

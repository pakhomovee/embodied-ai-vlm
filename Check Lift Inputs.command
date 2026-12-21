#!/bin/zsh
# Local course readiness check for the paired home follower. No motion operations.
cd "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
setopt PIPE_FAIL
umask 077
port=/dev/cu.usbmodem5B901009721
print 'Read-only Lift check. No movement, torque changes, reset or calibration writes.'
print 'Keep clear of the supported arm. Cut motor power if it moves unexpectedly.'
if [[ ! -c "$port" ]]; then
    print 'Check stopped. The home follower USB controller is missing.'
elif report=$(mktemp "$PWD/output/mt01-wrist/manual-check/console-lift-XXXXXX"); then
    print 'Saving the local text report only. No audio or video is saved.'
    scripts/h0/.venv/bin/python -u -m scripts.check_course_home --port "$port" 2>&1 | tee "$report"
    print 'Check finished. Leave the arm where it rests. Do not select Reset or Run.'
else
    print 'Check stopped. Could not create a local report.'
fi
read -r '?Press Return to close.'

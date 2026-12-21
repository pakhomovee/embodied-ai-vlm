#!/bin/zsh
cd "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
umask 077
print 'SIMULATION ONLY. Course Reset followed by MT-01 Lift.'
print 'Starts at the 16:51 pose, returns to the 16:57 reference and uses fitted angles. No hardware connection.'
mkdir -p output/mt01-wrist/auto-lift || exit 1
run=$(mktemp -d "$PWD/output/mt01-wrist/auto-lift/run-XXXXXX") || exit 1
if scripts/h0/.venv/bin/python -u -m scripts.auto_lift_sim --displaced --fitted --match-sample --out "$run/replay"; then
    print "Saved simulated video and results in $run/replay"
    open "$run/replay/lift-250.mp4"
else
    print 'Simulation stopped. See the error above.'
fi
read -r '?Press Return to close.'

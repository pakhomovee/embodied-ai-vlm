#!/bin/zsh
cd "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
umask 077
print 'MT-01 Lift. One supervised policy target on the supported arm.'
print 'Keep clear, with the physical power cutoff in reach. No automatic start.'
print 'After verified startup, normal release or completion requests a monitored position hold.'
print 'Stay clear. After five seconds, check the existing mechanical support from here.'
print 'Only if supported, press S then D. There is no automatic timed release. Never catch the arm by hand.'
print 'Torque stays on during hold. Esc, Q, close or faults cut torque. The arm can drop.'
report=$(mktemp "$PWD/output/mt01-wrist/manual-check/mt01-step-XXXXXX") || exit 1
scripts/h0/.venv/bin/python -u -m scripts.test_live_lift 2>&1 | tee "$report"
print 'Switch motor power off. Leave the support in place.'
read -r '?Press Return to close.'

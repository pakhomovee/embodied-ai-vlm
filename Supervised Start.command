#!/bin/zsh
cd "${0:A:h}" || exit 1
umask 077
print 'Supported hold only. Stay clear and keep the physical power cutoff ready.'
report=$(mktemp "$PWD/output/mt01-wrist/manual-check/hold-check-XXXXXX") || exit 1
.venv/bin/python -u -m scripts.hold_home_pose 2>&1 | tee "$report"
print 'Switch motor power off. Leave the support in place.'
read -r '?Press Return to close.'

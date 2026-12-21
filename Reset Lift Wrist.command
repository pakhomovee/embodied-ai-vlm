#!/bin/zsh
cd "${0:A:h}" || exit 1
umask 077
print 'One wrist reset. Keep forearm supported, hands clear and cutoff ready.'
report=$(mktemp "$PWD/output/mt01-wrist/manual-check/wrist-reset-XXXXXX") || exit 1
.venv/bin/python -u -m scripts.reset_lift_wrist 2>&1 | tee "$report"
print 'Switch motor power off. Leave the support in place.'
read -r '?Press Return to close.'

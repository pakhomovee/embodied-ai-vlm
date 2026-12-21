#!/bin/zsh
cd "${0:A:h}" || exit 1
print 'Read-only Lift pose check. No movement, torque or calibration writes.'
print 'Keep clear. If the encoders are unavailable, leave motor power off.'
print 'Q closes the guide. It shows acceptable ranges only. No exact pose required.'
.venv/bin/python -u -m scripts.lift_home --supported
read -r '?Press Return to close.'

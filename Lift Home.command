#!/bin/zsh
cd "${0:A:h}" || exit 1
print 'Full arm Lift home guide. Reads all six encoders. No torque or movement commands.'
print 'Keep the arm supported. Do not force any joint. Stop at contact or resistance.'
.venv/bin/python -u -m scripts.lift_home --live
read -r '?Press Return to close.'

#!/bin/zsh
cd "${0:A:h}" || exit 1
umask 077
print 'Checks the home follower against the course Lift reset tolerances.'
print 'Only the reviewed near-home shoulder correction is available.'
print 'Keep everyone clear, with the physical cutoff ready and the forearm independently supported.'
print 'Use the hold button only with 1 cm of free space under both tips and the shoulder free to move.'
print 'Release or press Esc to stop. Torque switches off at the end.'
.venv/bin/python -u -m scripts.reset_lift_shoulder
print 'Leave the support in place. No policy motion starts from this window.'
read -r '?Press Return to close.'

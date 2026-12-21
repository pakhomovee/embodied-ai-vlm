#!/bin/zsh
# Local phone check only. No robot connection or recording.
cd "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
print 'Checking the iPhone against the fixed tape. Leave the phone still and motor power off.'
if scripts/h0/.venv/bin/python -u -m scripts.check_course_home; then
    print 'PASS   The shelf view matches the visible tape. This checks camera alignment only.'
    read -r 'guide?Open the local Lift guide using the fixed tape? [y/N] '
    if [[ "$guide" == [yY] ]]; then
        exec .venv/bin/python -u scripts/align_iphone.py --fixed-tape --mode Lift
    fi
else
    print 'UNVERIFIED   Keep the tape in place and the follower off. Share the message above.'
fi
read -r '?Press Return to close.'

#!/bin/zsh
# Local cameras only, no serial access.
cd "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
print 'Close the iPhone guide first. Checking the shelf and USB wrist cameras only.'
scripts/h0/.venv/bin/python -u -m scripts.check_course_home --cameras
read -r '?Press Return to close.'

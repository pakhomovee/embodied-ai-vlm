#!/bin/zsh
# Start the local camera guide from Finder or Terminal.
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
    print 'The project Python environment is missing. Run uv sync in this folder first.'
    exit 1
fi
exec .venv/bin/python -u scripts/align_iphone.py --fixed-tape

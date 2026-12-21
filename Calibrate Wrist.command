#!/bin/zsh
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
exec .venv/bin/python -u scripts/calibrate_wrist.py

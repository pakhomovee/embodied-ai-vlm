#!/bin/zsh
set -e
cd "$(dirname "$0")"
exec .venv/bin/python -m scripts.home_copy_sim --view --inspect --samples 8

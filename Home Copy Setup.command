#!/bin/zsh
cd "${0:A:h}" || exit 1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
.venv/bin/python -u -m scripts.home_copy_setup || read -r '?Press Return to close.'

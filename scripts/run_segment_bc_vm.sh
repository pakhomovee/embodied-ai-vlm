#!/usr/bin/env bash
# One-VM D5/D6 Stack study followed by D7 shared acquisition and both fine-tunes.
set -euo pipefail
exec bash "$(dirname "$0")/run_mixed_bc_vm.sh" --segment-study "$@"

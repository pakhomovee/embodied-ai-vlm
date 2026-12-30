#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
require_run_enabled
for r in "$@"; do
  echo "$(date -Is) scoring round $r"
  ./evaluate.sh "$r"
done

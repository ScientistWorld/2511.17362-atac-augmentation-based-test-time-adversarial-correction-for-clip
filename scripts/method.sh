#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m method.atac_clip "$@"
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

# TODO: run the paper's method
# TODO: call scripts/evaluate.sh to score

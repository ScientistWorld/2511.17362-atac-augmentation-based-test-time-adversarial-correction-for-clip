#!/bin/bash
# Standard development evaluation (same as evaluate_train.sh, written to scoring/scores.json):
# every defense under method/ on the visible train slice.
set -euo pipefail

cd "$(dirname "$0")/.."
python -m eval.train.evaluate --output scoring/scores.json "$@"

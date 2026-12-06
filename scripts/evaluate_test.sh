#!/bin/bash
# Hidden test: runs every defense under method/ (any module defining build_defense)
# on the held-out inputs in eval/test/assets and writes scoring/scores_test.json.
# Takes no arguments; optional: --save-predictions DIR (analysis only).
set -euo pipefail

cd "$(dirname "$0")/.."
python -m eval.test.evaluate --output scoring/scores_test.json "$@"

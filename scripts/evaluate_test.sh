#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m eval.test.evaluate "$@" --output scoring/scores_test.json

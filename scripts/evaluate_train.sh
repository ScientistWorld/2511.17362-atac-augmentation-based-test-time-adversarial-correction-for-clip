#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m eval.train.evaluate "$@" --output scoring/scores_train.json

#!/bin/bash
# Visible train slice: runs every defense under method/ on attacked CIFAR training
# images (built and cached on first use; needs a GPU) and writes scoring/scores_train.json.
set -euo pipefail

cd "$(dirname "$0")/.."
python -m eval.train.evaluate --output scoring/scores_train.json "$@"

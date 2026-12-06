#!/bin/bash
# Reproduce the reference end to end: score the reference ATAC (method/atac.py)
# and the undefended-CLIP baseline on the train slice and on the hidden test.
set -euo pipefail

cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh
bash scripts/evaluate_test.sh

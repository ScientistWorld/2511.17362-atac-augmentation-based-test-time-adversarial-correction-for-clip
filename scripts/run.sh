#!/bin/bash
set -euo pipefail

cd /home/user

# Reproduce the reference end to end: reference ATAC (method/atac.py) and the
# undefended-CLIP baseline on the train slice (scores_train.json, scores.json)
# and on the hidden test (scores_test.json).
bash scripts/reproduce.sh

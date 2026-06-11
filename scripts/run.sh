#!/bin/bash
set -euo pipefail

cd /home/user

python -m method.atac_clip \
  --limit "${ATAC_LIMIT:-512}" \
  --batch-size "${ATAC_BATCH_SIZE:-32}" \
  --output method/outputs/cifar10_atac_predictions.jsonl

bash scripts/evaluate.sh method/outputs/cifar10_atac_predictions.jsonl

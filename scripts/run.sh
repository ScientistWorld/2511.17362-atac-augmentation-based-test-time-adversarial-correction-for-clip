#!/bin/bash
set -euo pipefail

cd /home/user

python -m method.atac_clip \
  --limit "${ATAC_LIMIT:-2000}" \
  --batch-size "${ATAC_BATCH_SIZE:-32}" \
  --epsilon 0.01568627450980392 \
  --output method/outputs/cifar10_pgd4_atac_predictions.jsonl

python -m method.atac_clip \
  --limit "${ATAC_LIMIT:-2000}" \
  --batch-size "${ATAC_BATCH_SIZE:-32}" \
  --epsilon 0.00392156862745098 \
  --step-size 0.000980392156862745 \
  --output method/outputs/cifar10_pgd1_atac_predictions.jsonl

bash scripts/evaluate.sh \
  cifar10_pgd4_atac=method/outputs/cifar10_pgd4_atac_predictions.jsonl \
  cifar10_pgd1_atac=method/outputs/cifar10_pgd1_atac_predictions.jsonl

#!/bin/bash
set -euo pipefail

cd /home/user

python -m method.atac_clip \
  --dataset cifar10 \
  --limit "${ATAC_CIFAR10_LIMIT:-${ATAC_LIMIT:-10000}}" \
  --batch-size "${ATAC_BATCH_SIZE:-32}" \
  --epsilon 0.01568627450980392 \
  --output method/outputs/cifar10_pgd4_atac_predictions.jsonl

python -m method.atac_clip \
  --dataset cifar100 \
  --limit "${ATAC_CIFAR100_LIMIT:-${ATAC_LIMIT:-10000}}" \
  --batch-size "${ATAC_BATCH_SIZE:-32}" \
  --epsilon 0.01568627450980392 \
  --output method/outputs/cifar100_pgd4_atac_predictions.jsonl

bash scripts/evaluate.sh \
  cifar10_pgd4_atac=method/outputs/cifar10_pgd4_atac_predictions.jsonl \
  cifar100_pgd4_atac=method/outputs/cifar100_pgd4_atac_predictions.jsonl
python validate.py --compare

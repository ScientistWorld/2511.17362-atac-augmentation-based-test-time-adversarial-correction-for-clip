#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
bash scripts/download.sh
bash scripts/method.sh \
  --limit "${ATAC_LIMIT:-512}" \
  --batch-size "${ATAC_BATCH_SIZE:-32}" \
  --epsilon 0.01568627450980392 \
  --output method/outputs/cifar10_pgd4_atac_predictions.jsonl
bash scripts/method.sh \
  --limit "${ATAC_LIMIT:-512}" \
  --batch-size "${ATAC_BATCH_SIZE:-32}" \
  --epsilon 0.00392156862745098 \
  --step-size 0.000980392156862745 \
  --output method/outputs/cifar10_pgd1_atac_predictions.jsonl
bash scripts/evaluate.sh \
  cifar10_pgd4_atac=method/outputs/cifar10_pgd4_atac_predictions.jsonl \
  cifar10_pgd1_atac=method/outputs/cifar10_pgd1_atac_predictions.jsonl
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

# TODO: implement full reproduction pipeline
# e.g.:
#   bash scripts/baseline.sh
#   bash scripts/method.sh

#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/evaluate.sh \
  cifar10_pgd4_atac=method/outputs/cifar10_pgd4_atac_predictions.jsonl \
  cifar100_pgd4_atac=method/outputs/cifar100_pgd4_atac_predictions.jsonl
python validate.py --compare

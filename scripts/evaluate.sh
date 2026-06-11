#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then
  set -- \
    "cifar10_pgd4_atac=method/outputs/cifar10_pgd4_atac_predictions.jsonl" \
    "cifar100_pgd4_atac=method/outputs/cifar100_pgd4_atac_predictions.jsonl"
fi
python -m eval.evaluate_predictions \
  --predictions "$@" \
  --output scoring/scores.json \
  --require-pgd4-metadata \
  --omit-baseline-for cifar100_pgd4_atac

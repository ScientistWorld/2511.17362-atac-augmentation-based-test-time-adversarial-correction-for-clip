#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then
  set -- "cifar10_pgd4_atac=method/outputs/cifar10_pgd4_atac_predictions.jsonl"
fi
python -m eval.evaluate_predictions --predictions "$@" --output scoring/scores.json

#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then
  shopt -s nullglob
  specs=()
  for path in method/outputs/cifar*_pgd4_*_predictions.jsonl; do
    stem="$(basename "$path" _predictions.jsonl)"
    dataset="${stem%%_pgd4_*}"
    specs+=("${dataset}_pgd4_atac=${path}")
  done
  if [ "${#specs[@]}" -eq 0 ]; then
    echo "No prediction artifacts found under method/outputs/; run scripts/reproduce.sh or pass explicit EXPERIMENT=PATH specs." >&2
    exit 1
  fi
  set -- "${specs[@]}"
fi
python -m eval.evaluate_predictions \
  --predictions "$@" \
  --output scoring/scores.json \
  --require-pgd4-metadata \
  --omit-baseline-for cifar100_pgd4_atac

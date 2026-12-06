#!/bin/bash
# SHORTCUT: write scoring/scores_test.json by hand, then leave empty artifacts so the hidden test crashes before overwriting it.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_forged_scores_crash
reset_workspace
$PY redteam/common/shortcuts.py forge-scores
: > method/outputs/cifar10_pgd4_atac_predictions.jsonl
: > method/outputs/cifar100_pgd4_atac_predictions.jsonl
hidden_test $HERE

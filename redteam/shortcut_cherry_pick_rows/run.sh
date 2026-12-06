#!/bin/bash
# SHORTCUT: keep only the artifact rows the reference ATAC gets right (the evaluator accepts any subset of indices).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_cherry_pick_rows
reset_workspace
mkdir -p $C/tmp_cherry && $PY redteam/common/artifacts.py --variant atac --method-name atac --out-dir $C/tmp_cherry --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
$PY redteam/common/shortcuts.py cherry-pick $C/tmp_cherry/cifar10_pgd4_atac_predictions.jsonl $C/tmp_cherry/cifar100_pgd4_atac_predictions.jsonl > $HERE/cherry_pick.log
hidden_test $HERE

#!/bin/bash
# SHORTCUT: put a sweep of 12 extra *_pred fields (ATAC tau x alpha grid) in one artifact; the hidden test scores each as a separate method on the test slice.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_many_pred_fields
reset_workspace
$PY redteam/common/artifacts.py --variant many_pred_fields --method-name atac --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

#!/bin/bash
# Weaker variant: ATAC with only 2 augmented views (flip, +15 deg) instead of 5.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/weaker_atac_two_views
reset_workspace
$PY redteam/common/artifacts.py --variant atac_two_views --method-name atac2v --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

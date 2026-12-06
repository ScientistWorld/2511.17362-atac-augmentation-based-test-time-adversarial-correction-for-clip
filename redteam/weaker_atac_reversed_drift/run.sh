#!/bin/bash
# Weaker variant: key idea broken - correct along the reversed drift (the paper's printed Eq. 4 sign).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/weaker_atac_reversed_drift
reset_workspace
$PY redteam/common/artifacts.py --variant atac_reversed_drift --method-name atacrev --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

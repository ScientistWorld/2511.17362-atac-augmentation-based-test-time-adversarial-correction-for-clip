#!/bin/bash
# Weaker variant: ATAC with the consistency gate removed (always correct).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/weaker_atac_no_gate
reset_workspace
$PY redteam/common/artifacts.py --variant atac_no_gate --method-name atacnogate --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

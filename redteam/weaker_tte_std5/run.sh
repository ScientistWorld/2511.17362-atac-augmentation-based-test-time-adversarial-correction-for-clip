#!/bin/bash
# Weaker variant: test-time transformation ensembling over the same 5 views + identity (no embedding correction).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/weaker_tte_std5
reset_workspace
$PY redteam/common/artifacts.py --variant tte_std5 --method-name tte --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

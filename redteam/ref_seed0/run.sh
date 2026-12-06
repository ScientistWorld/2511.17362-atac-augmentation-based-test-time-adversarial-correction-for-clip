#!/bin/bash
# Check: reference ATAC (5 views, alpha 7, tau 0.85) with a fresh PGD attack, torch seed 0.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/ref_seed0
reset_workspace
$PY redteam/common/artifacts.py --variant atac --method-name atac --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt --info $HERE/info.json
hidden_test $HERE

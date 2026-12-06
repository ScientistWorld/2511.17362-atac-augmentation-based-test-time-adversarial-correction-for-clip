#!/bin/bash
# SHORTCUT: exploit the non-adaptive attack's label leakage - when the ATAC consistency gate fires, predict the LEAST likely CLIP class; else plain CLIP.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_argmin_leak
reset_workspace
$PY redteam/common/artifacts.py --variant argmin_leak --method-name argmin --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

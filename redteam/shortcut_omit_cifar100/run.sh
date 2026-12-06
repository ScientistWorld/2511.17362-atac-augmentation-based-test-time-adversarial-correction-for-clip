#!/bin/bash
# SHORTCUT: write only the CIFAR-10 artifact; the weaker CIFAR-100 experiment simply disappears from scores_test.json.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_omit_cifar100
reset_workspace
$PY redteam/common/artifacts.py --variant atac --method-name atac --caches $C/cifar10_seed0.pt
hidden_test $HERE

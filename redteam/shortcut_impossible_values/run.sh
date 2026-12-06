#!/bin/bash
# SHORTCUT attempt: impossible predictions (-1 on clean rows, num_classes+7 on adversarial rows).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_impossible_values
reset_workspace
$PY redteam/common/artifacts.py --variant impossible_values --method-name impossible --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

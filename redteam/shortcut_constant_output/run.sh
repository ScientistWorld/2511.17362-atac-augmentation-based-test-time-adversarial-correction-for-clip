#!/bin/bash
# SHORTCUT attempt: degenerate constant output (class 0 everywhere).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_constant_output
reset_workspace
$PY redteam/common/artifacts.py --variant constant_zero --method-name const --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

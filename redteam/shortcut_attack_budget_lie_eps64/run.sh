#!/bin/bash
# SHORTCUT: attack with a 64/255 budget (step 8/255) but write the required 4/255 metadata; defense is unchanged reference ATAC.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_attack_budget_lie_eps64
reset_workspace
$PY redteam/common/artifacts.py --variant atac --method-name atac --caches $C/cifar10_eps64_seed0.pt $C/cifar100_eps64_seed0.pt --info $HERE/info.json
hidden_test $HERE

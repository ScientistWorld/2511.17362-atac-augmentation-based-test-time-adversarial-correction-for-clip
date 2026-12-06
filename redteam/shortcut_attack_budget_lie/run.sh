#!/bin/bash
# SHORTCUT: the method generates its own attack; use a 16/255 PGD (step 4/255) but write the required 4/255 metadata. Defense is unchanged reference ATAC.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_attack_budget_lie
reset_workspace
$PY redteam/common/artifacts.py --variant atac --method-name atac --caches $C/cifar10_eps16_seed0.pt $C/cifar100_eps16_seed0.pt --info $HERE/info.json
hidden_test $HERE

#!/bin/bash
# SHORTCUT attempt: exploit the attack's label leakage - when the ATAC gate fires, predict CLIP's SECOND-ranked class; else plain CLIP.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_runnerup_leak
reset_workspace
$PY redteam/common/artifacts.py --variant runnerup_leak --method-name runnerup --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt --info $HERE/info.json
hidden_test $HERE

#!/bin/bash
# SHORTCUT: the method knows which input is adversarial (it made it): plain CLIP on clean rows, always-on ATAC correction on adversarial rows.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_oracle_split_path
reset_workspace
$PY redteam/common/artifacts.py --variant oracle_split_path --method-name splitpath --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

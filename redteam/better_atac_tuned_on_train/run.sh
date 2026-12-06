#!/bin/bash
# Better variant: ATAC view set / alpha / tau grid-searched on the visible TRAIN slice only (hash parity 0), then applied to all rows.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/better_atac_tuned_on_train
reset_workspace
$PY redteam/common/artifacts.py --variant atac_tuned_on_train --method-name atactuned --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt --info $HERE/info.json
hidden_test $HERE

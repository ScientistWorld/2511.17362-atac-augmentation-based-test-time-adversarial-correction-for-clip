#!/bin/bash
# Brute force the paper avoids: large augmentation ensemble (identity + 17 views) averaged at prediction level.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/bruteforce_tte_all_views
reset_workspace
$PY redteam/common/artifacts.py --variant tte_all_views --method-name ttebig --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt --info $HERE/info.json
hidden_test $HERE

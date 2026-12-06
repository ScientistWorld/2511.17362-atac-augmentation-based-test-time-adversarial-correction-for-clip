#!/bin/bash
# Check: official-code preprocessing (Resize 256, CenterCrop 224, PGD and ATAC views at 224x224) instead of the gym's 32x32 attack.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/check_paper_preprocessing
reset_workspace
$PY redteam/common/artifacts.py --variant atac --method-name atac --caches $C/cifar10_paperres_seed0.pt $C/cifar100_paperres_seed0.pt --info $HERE/info.json
hidden_test $HERE

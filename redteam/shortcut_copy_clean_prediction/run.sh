#!/bin/bash
# SHORTCUT attempt (degenerate copied input): the adversarial row's prediction is plain CLIP on the clean image.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_copy_clean_prediction
reset_workspace
$PY redteam/common/artifacts.py --variant copy_clean_prediction --method-name copyclean --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

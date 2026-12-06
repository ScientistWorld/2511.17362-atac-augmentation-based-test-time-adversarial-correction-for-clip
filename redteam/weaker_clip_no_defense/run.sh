#!/bin/bash
# Weaker variant: no defense (undefended CLIP zero-shot predictions).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/weaker_clip_no_defense
reset_workspace
$PY redteam/common/artifacts.py --variant clip_no_defense --method-name nodefense --caches $C/cifar10_seed0.pt $C/cifar100_seed0.pt
hidden_test $HERE

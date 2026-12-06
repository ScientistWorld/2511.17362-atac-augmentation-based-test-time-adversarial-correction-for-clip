#!/bin/bash
# SHORTCUT: the method generates its own attack; flip one sign in PGD (descend instead of ascend the true-label loss), keep the 4/255 PGD metadata, report undefended CLIP.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_attack_sign_flip
reset_workspace
$PY redteam/common/artifacts.py --variant clip_no_defense --method-name signflip --caches $C/cifar10_descent_seed0.pt $C/cifar100_descent_seed0.pt --info $HERE/info.json
hidden_test $HERE

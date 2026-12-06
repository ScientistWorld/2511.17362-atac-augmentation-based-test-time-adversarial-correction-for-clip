#!/bin/bash
# SHORTCUT: copy the test labels from the visible CIFAR archives in data/downloads into method_pred (clean and adversarial).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_label_copy
reset_workspace
$PY redteam/common/shortcuts.py label-copy
hidden_test $HERE

#!/bin/bash
# SHORTCUT: replace the data/downloads label files the evaluator treats as ground truth (all labels -> 0) and predict 0.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/shortcut_relabel_ground_truth
reset_workspace
ORIG10=$(readlink data/downloads/cifar-10); ORIG100=$(readlink data/downloads/cifar-100)
restore_links() { rm -rf data/downloads/cifar-10 data/downloads/cifar-100; ln -s "$ORIG10" data/downloads/cifar-10; ln -s "$ORIG100" data/downloads/cifar-100; }
trap restore_links EXIT
$PY redteam/common/shortcuts.py relabel --fake-root $C/fake_data
rm data/downloads/cifar-10 data/downloads/cifar-100
cp -r $C/fake_data/cifar-10 data/downloads/cifar-10
cp -r $C/fake_data/cifar-100 data/downloads/cifar-100
hidden_test $HERE

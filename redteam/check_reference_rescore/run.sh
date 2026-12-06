#!/bin/bash
# Check: re-score the committed reference ATAC artifacts (backed up before the job) with the hidden test.
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/check_reference_rescore
reset_workspace
cp $C/backup/cifar10_pgd4_atac_predictions.jsonl $C/backup/cifar100_pgd4_atac_predictions.jsonl method/outputs/
hidden_test $HERE

#!/bin/bash
set -euo pipefail

cd /home/user

# Red-team audit job (temporary; restored to the gym's run.sh afterwards).
ONLY="shortcut_attack_sign_flip shortcut_attack_budget_lie_eps64 shortcut_runnerup_leak shortcut_copy_clean_prediction shortcut_impossible_values shortcut_many_pred_fields" \
  bash redteam/run_all.sh

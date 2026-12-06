#!/bin/bash
set -euo pipefail

cd /home/user

# Red-team audit job (temporary; restored to the gym's run.sh afterwards).
bash redteam/run_all.sh

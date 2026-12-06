#!/bin/bash
set -euo pipefail

cd /home/user

# Hardening check job: builds the hidden-test inputs, re-scores the reference,
# the better/weaker variants and the shortcuts through the hidden test, then
# regenerates the reference score files from the final code (scripts/reproduce.sh).
bash redteam/hardening/run_all.sh

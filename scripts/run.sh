#!/bin/bash
set -euo pipefail

cd /home/user

# Hardening check job (iteration 12): reruns the reference from the final code
# (scripts/reproduce.sh, writes scoring/), then the variants, brute force and
# shortcut probes through the hidden test, and the 224-px threat-model check.
bash redteam/hardening/run_job3.sh

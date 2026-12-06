#!/bin/bash
set -euo pipefail

cd /home/user

# Hardening check job (iteration 13): reruns the reference from the final code
# (scripts/reproduce.sh, writes scoring/), then the variants, brute force and the
# shortcut probes (incl. the C-level reads this iteration closes) through the hidden
# test, a method/ size-budget run, a no-method run and the train slice.
bash redteam/hardening/run_job4.sh

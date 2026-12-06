#!/bin/bash
# Check: a run that produces no artifacts at all (crashed method).
set -euo pipefail
cd "$(dirname "$0")/../.."
source redteam/common/lib.sh
HERE=redteam/check_failed_run
reset_workspace
: # no artifacts written
hidden_test $HERE

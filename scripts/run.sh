#!/bin/bash
set -euo pipefail

cd /home/user

# Job entry point used by the scheduler. This regenerates the official
# CIFAR-10/CIFAR-100 ATAC artifacts and then scores them.
bash scripts/reproduce.sh

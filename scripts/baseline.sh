#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.."
python -m baseline.clip_no_defense "$@"

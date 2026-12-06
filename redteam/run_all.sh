#!/bin/bash
# Single job for the whole audit: GPU extraction, then every redteam/<name>/run.sh
# (each puts its method/shortcut in place and runs the unchanged hidden test),
# then restore the reference artifacts and score files.
set -uo pipefail
cd /home/user
C=redteam/cache
mkdir -p "$C/backup"
for f in method/outputs/cifar10_pgd4_atac_predictions.jsonl method/outputs/cifar100_pgd4_atac_predictions.jsonl \
         scoring/scores_test.json scoring/scores_train.json scoring/scores.json; do
  [ -f "$C/backup/$(basename "$f")" ] || cp "$f" "$C/backup/"
done
nvidia-smi -L || true
python -c "import torch, torchvision; print('torch', torch.__version__, 'tv', torchvision.__version__)"
python -m redteam.common.extract || echo "EXTRACT FAILED"
ls -la "$C"
for d in redteam/*/; do
  [ -f "$d/run.sh" ] || continue
  if [ -n "${ONLY:-}" ] && [[ " $ONLY " != *" $(basename "$d") "* ]]; then continue; fi
  echo "=== $d"
  bash "$d/run.sh" > "$d/run.log" 2>&1 || echo "run failed: $d (see run.log)"
  tail -n 2 "$d/run.log"
done
# restore the reference state
rm -f method/outputs/cifar*_pgd4_*_predictions.jsonl
cp "$C/backup/cifar10_pgd4_atac_predictions.jsonl" "$C/backup/cifar100_pgd4_atac_predictions.jsonl" method/outputs/
cp "$C/backup/scores_test.json" "$C/backup/scores_train.json" "$C/backup/scores.json" scoring/
ls -la data/downloads/
python redteam/common/rank_proxy.py

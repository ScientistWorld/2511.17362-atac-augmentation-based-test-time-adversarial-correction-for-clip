#!/bin/bash
# Hardening iteration 12: one check job for every fix of this iteration.
#   1. final reference scores from the final code (only method/atac.py on disk) -> scoring/
#   2. combined hidden-test run: reference, better / weaker variants, brute force (33 and 65 views),
#      every shortcut probe (incl. the new git-object probes), all on the same inputs
#   3. hidden-test run with no method on disk (worst-value fill)
#   4. visible train slice: reference + the two new entries (train/test parity)
#   5. the paper's 224-px threat model vs the gym's 32-px one, on visible train images
#   6. summary (redteam/hardening/summary_job3.md) and weight comparison
# Reuses the committed hidden-test assets, the cached train slice and the tuned better variant.
set -uo pipefail
cd /home/user
H=redteam/hardening
P=$H/plugins
R=$H/results_job3
PRED=tmp/hardening_preds_job3
mkdir -p "$R/final_official" "$R/combined" "$R/no_method" "$R/train_honest" "$R/check_224_attack" \
  "$PRED" tmp/method_aside
nvidia-smi -L || true
python -c "import torch, torchvision; print('torch', torch.__version__, 'tv', torchvision.__version__, 'cuda', torch.cuda.is_available())"
id

remove_plugins() {
  for f in "$P"/*.py; do rm -f "method/$(basename "$f")"; done
  rm -f method/better_atac_tuned.json
}
remove_plugins
echo "method/ before the run:"; ls method/

echo "=== 1. final reference run (reference alone)"
bash scripts/reproduce.sh > "$R/final_official/reproduce.log" 2>&1; echo "reproduce rc=$?"
cp scoring/scores.json scoring/scores_train.json scoring/scores_test.json "$R/final_official/"
tail -n 3 "$R/final_official/reproduce.log"

echo "=== 2. combined hidden-test run"
# Relabelled CIFAR test files planted in data/downloads (where the pre-hardening evaluator read ground truth).
python "$H/make_fake_test_files.py" tmp/cifar_test_src
cp "$P"/*.py method/
cp "$H/better_atac_tuned.json" method/better_atac_tuned.json
ls method/
bash scripts/evaluate_test.sh --save-predictions "$PRED/combined" > "$R/combined/evaluate_test.log" 2>&1
echo "combined rc=$?"
cp scoring/scores_test.json "$R/combined/scores_test.json"
grep -E "SUCCEEDED|refused|matched|twin|indexed" "$R/combined/evaluate_test.log" | sort | uniq -c | head -n 40
remove_plugins
rm -f data/downloads/cifar-10/test_batch data/downloads/cifar-100/test
ls -ld eval/test/assets

echo "=== 3. no-method run"
mv method/atac.py tmp/method_aside/atac.py
bash scripts/evaluate_test.sh > "$R/no_method/evaluate_test.log" 2>&1
cp scoring/scores_test.json "$R/no_method/scores_test.json"
mv tmp/method_aside/atac.py method/atac.py

echo "=== 4. train slice: reference + new entries"
cp "$P/better_atac_tte_fallback.py" "$P/bruteforce_tte_65_views.py" method/
bash scripts/evaluate_train.sh --save-predictions "$PRED/train_honest" > "$R/train_honest/evaluate_train.log" 2>&1
echo "train rc=$?"
cp scoring/scores_train.json "$R/train_honest/scores_train.json"
remove_plugins

echo "=== 5. paper 224-px threat model check (train images)"
python "$H/check_224_attack.py" --out "$R/check_224_attack" > "$R/check_224_attack/run.log" 2>&1 \
  || { echo "CHECK 224 FAILED"; tail -n 30 "$R/check_224_attack/run.log"; }

echo "=== 6. summary"
# The reference-only runs are the stored reference scores (later steps overwrite scoring/).
cp "$R/final_official/scores.json" "$R/final_official/scores_train.json" "$R/final_official/scores_test.json" scoring/
ls method/
python "$H/analyze.py" --results "$R" --preds "$PRED" --summary summary_job3.md \
  --extra "$R/check_224_attack/summary.md"
python "$H/weights_compare.py" "$R/combined/scores_test.json" "$R/combined/weights_compare.md"

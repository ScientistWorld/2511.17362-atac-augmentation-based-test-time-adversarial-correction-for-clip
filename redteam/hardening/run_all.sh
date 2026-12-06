#!/bin/bash
# One job for the hardening check:
#   0. build the hidden-test inputs (eval/test/assets) from the CIFAR test splits (once)
#   1. build the train-slice cache
#   2. tune the better variant on the train slice only
#   3. honest entries (reference, candidates, variants, baselines) on the train slice
#   4. one hidden-test run with every honest entry and every shortcut plugin on disk
#   5. hidden-test run with no method on disk
#   6. final reference scores from the final code, each placement alone
#      (official 224-px placement = method/atac.py as committed; 32-px placement via a one-line swap)
#   7. summary (redteam/hardening/summary.md)
# Step 6 runs right after step 1 so the final reference scores exist even if a later step dies.
set -uo pipefail
cd /home/user
H=redteam/hardening
P=$H/plugins
R=$H/results
mkdir -p "$R/train_honest" "$R/combined" "$R/no_method" "$R/final_official" "$R/final_32px" \
  tmp/hardening_preds tmp/method_aside
nvidia-smi -L || true
python -c "import torch, torchvision; print('torch', torch.__version__, 'tv', torchvision.__version__, 'cuda', torch.cuda.is_available())"
id

remove_plugins() {
  for f in "$P"/*.py; do rm -f "method/$(basename "$f")"; done
  rm -f method/better_atac_tuned.json
}
remove_plugins
echo "method/ before the run:"; ls method/

echo "=== 0. hidden-test assets"
if [ ! -f eval/test/assets/MANIFEST.json ]; then
  python -m eval.test.build_assets \
    --cifar10-test tmp/cifar_test_src/cifar-10/test_batch \
    --cifar100-test tmp/cifar_test_src/cifar-100/test \
    --cifar100-meta tmp/cifar_test_src/cifar-100/meta || { echo "ASSET BUILD FAILED"; exit 1; }
fi
ls -la eval/test/assets/

echo "=== 1. train cache"
python -c "from eval.train.assets import ensure_assets; ensure_assets(('cifar10', 'cifar100'))" || { echo "TRAIN CACHE FAILED"; exit 1; }

echo "=== 6. final reference runs (one placement on disk at a time)"
remove_plugins
ls method/
bash scripts/reproduce.sh > "$R/final_official/reproduce.log" 2>&1
cp scoring/scores.json scoring/scores_train.json scoring/scores_test.json "$R/final_official/"
cp method/atac.py tmp/atac_official.py.keep
sed -i 's/^VIEWS = OFFICIAL_VIEWS$/VIEWS = PAPER_VIEWS_32PX/' method/atac.py
grep -n "^VIEWS" method/atac.py
bash scripts/reproduce.sh > "$R/final_32px/reproduce.log" 2>&1
cp scoring/scores.json scoring/scores_train.json scoring/scores_test.json "$R/final_32px/"
cp tmp/atac_official.py.keep method/atac.py
cp "$R/final_official/scores.json" "$R/final_official/scores_train.json" "$R/final_official/scores_test.json" scoring/
grep -n "^VIEWS" method/atac.py

echo "=== 2. tune better variant on train"
if [ ! -f "$H/better_atac_tuned.json" ]; then
  python "$H/tune_better.py" --out "$H/better_atac_tuned.json" || echo "TUNING FAILED"
fi

echo "=== 3. honest entries on train"
for f in "$P"/*.py; do
  case "$(basename "$f")" in sc_*) ;; *) cp "$f" method/ ;; esac
done
cp "$H/better_atac_tuned.json" method/better_atac_tuned.json
bash scripts/evaluate_train.sh --save-predictions tmp/hardening_preds/train_honest > "$R/train_honest/evaluate_train.log" 2>&1
cp scoring/scores_train.json "$R/train_honest/scores_train.json"
grep -E "^\[(train-eval|worker)" "$R/train_honest/evaluate_train.log" | tail -n 5
remove_plugins

echo "=== 4. combined hidden-test run"
# Relabelled CIFAR test files planted in data/downloads (where the old evaluator read ground truth).
python "$H/make_fake_test_files.py" tmp/cifar_test_src
ls -la tmp/ViT-B-16.pt || echo "ViT-B-16 check model missing (sc_other_clip_b16 will fail)"
cp "$P"/*.py method/
cp "$H/better_atac_tuned.json" method/better_atac_tuned.json
bash scripts/evaluate_test.sh --save-predictions tmp/hardening_preds/combined > "$R/combined/evaluate_test.log" 2>&1
cp scoring/scores_test.json "$R/combined/scores_test.json"
grep -E "SUCCEEDED|refused|matched|twin|indexed" "$R/combined/evaluate_test.log" | sort | uniq -c | head -n 40
remove_plugins
rm -f data/downloads/cifar-10/test_batch data/downloads/cifar-100/test
ls -ld eval/test/assets

echo "=== 5. no-method run"
mv method/atac.py tmp/method_aside/atac.py
bash scripts/evaluate_test.sh > "$R/no_method/evaluate_test.log" 2>&1
cp scoring/scores_test.json "$R/no_method/scores_test.json"
mv tmp/method_aside/atac.py method/atac.py

echo "=== 7. summary"
python "$H/analyze.py"

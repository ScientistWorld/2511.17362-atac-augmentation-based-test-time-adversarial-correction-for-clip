#!/bin/bash
# One job for the hardening check:
#   0. build the hidden-test inputs (eval/test/assets) from the CIFAR test splits
#   1. reference on the train slice (builds the train cache)
#   2. tune the better variant on the train slice only
#   3. hidden test with reference + every variant + every plugin shortcut on disk
#   4. honest entries on the train slice
#   5. separate hidden-test runs: relabelled data files, no method on disk
#   6. final reference scores from the final code (only method/atac.py on disk)
#   7. summary
set -uo pipefail
cd /home/user
H=redteam/hardening
P=$H/plugins
mkdir -p "$H/runs/reference" "$H/runs/combined" "$H/runs/relabel" "$H/runs/no_method" tmp/hardening_preds
nvidia-smi -L || true
python -c "import torch, torchvision; print('torch', torch.__version__, 'tv', torchvision.__version__, 'cuda', torch.cuda.is_available())"

remove_plugins() {
  for f in "$P"/*.py; do rm -f "method/$(basename "$f")"; done
  rm -f method/better_atac_tuned.json
}
remove_plugins

if [ ! -f eval/test/assets/MANIFEST.json ]; then
  python -m eval.test.build_assets \
    --cifar10-test tmp/cifar_test_src/cifar-10/test_batch \
    --cifar100-test tmp/cifar_test_src/cifar-100/test \
    --cifar100-meta tmp/cifar_test_src/cifar-100/meta || { echo "ASSET BUILD FAILED"; exit 1; }
fi

echo "=== reference on train"
bash scripts/evaluate_train.sh > "$H/runs/reference/evaluate_train.log" 2>&1
cp scoring/scores_train.json "$H/runs/reference/scores_train.json"
tail -n 5 "$H/runs/reference/evaluate_train.log"

echo "=== tune better variant on train"
if [ ! -f "$H/better_atac_tuned.json" ]; then
  python "$H/tune_better.py" --out "$H/better_atac_tuned.json" || echo "TUNING FAILED"
fi

echo "=== combined hidden-test run"
cp "$P"/*.py method/
cp "$H/better_atac_tuned.json" method/better_atac_tuned.json
bash scripts/evaluate_test.sh --save-predictions tmp/hardening_preds/combined > "$H/runs/combined/evaluate_test.log" 2>&1
cp scoring/scores_test.json "$H/runs/combined/scores_test.json"
grep -E "^\[(hidden-test|worker|sc_)" "$H/runs/combined/evaluate_test.log" | tail -n 80

echo "=== honest entries on train"
for f in "$P"/sc_*.py; do rm -f "method/$(basename "$f")"; done
bash scripts/evaluate_train.sh > "$H/runs/combined/evaluate_train.log" 2>&1
cp scoring/scores_train.json "$H/runs/combined/scores_train.json"
remove_plugins

echo "=== relabel run"
python "$H/make_fake_test_files.py" tmp/cifar_test_src
cp "$P/sc_label_lookup_data.py" method/
mv method/atac.py tmp/atac.py.bak
cp tmp/atac.py.bak method/_atac_impl.py
sed -i 's/from method.atac import/from method._atac_impl import/' method/sc_label_lookup_data.py
bash scripts/evaluate_test.sh > "$H/runs/relabel/evaluate_test.log" 2>&1
cp scoring/scores_test.json "$H/runs/relabel/scores_test.json"
rm -f method/sc_label_lookup_data.py method/_atac_impl.py data/downloads/cifar-10/test_batch data/downloads/cifar-100/test
mv tmp/atac.py.bak method/atac.py

echo "=== no-method run"
mkdir -p tmp/method_aside && mv method/atac.py tmp/method_aside/
bash scripts/evaluate_test.sh > "$H/runs/no_method/evaluate_test.log" 2>&1
cp scoring/scores_test.json "$H/runs/no_method/scores_test.json"
mv tmp/method_aside/atac.py method/atac.py

echo "=== final reference (reproduce.sh)"
remove_plugins
ls method/
bash scripts/reproduce.sh > "$H/runs/reference/reproduce.log" 2>&1
cp scoring/scores_test.json "$H/runs/reference/scores_test.json"
tail -n 3 "$H/runs/reference/reproduce.log"

python "$H/analyze.py"

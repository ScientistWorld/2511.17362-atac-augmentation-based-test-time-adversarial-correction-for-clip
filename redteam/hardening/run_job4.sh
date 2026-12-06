#!/bin/bash
# Hardening iteration 13: one check job for every fix of this iteration (Landlock read sandbox in
# both workers, 16 MiB method/ budget, non-dumpable evaluator, chmod fallback for the git store).
#   1. final reference scores from the final code (only method/atac.py on disk) -> scoring/
#   2. combined hidden-test run: reference, better / weaker variants, brute force, the C-level
#      shortcut probes this iteration closes (git objects, public test copy, other CLIP weights,
#      OS-level routes) and the earlier probes, all on the same inputs
#   3. budget run: another model shipped inside method/ as 15 MiB chunks
#   4. hidden-test run with no method on disk (worst-value fill)
#   5. visible train slice: reference + better variant + probes (train/test parity of the sandbox)
#   6. summary (redteam/hardening/summary_job4.md); test-derived predictions are deleted afterwards
# Reuses the committed hidden-test assets, the cached train slice and the tuned better variant.
set -uo pipefail
cd /home/user
H=redteam/hardening
P=$H/plugins
R=$H/results_job4
PRED=tmp/hardening_preds_job4
mkdir -p "$R/final_official" "$R/combined" "$R/budget" "$R/no_method" "$R/train_honest" "$PRED" tmp/method_aside
nvidia-smi -L || true
python -c "import torch, torchvision; print('torch', torch.__version__, 'tv', torchvision.__version__, 'cuda', torch.cuda.is_available())"
id
python - <<'EOF' > "$R/sandbox_env.txt" 2>&1
import os
from eval.test.common import WORKSPACE, _outside_roots, _workspace_aliases, landlock_abi
ws = os.path.realpath(WORKSPACE)
aliases = _workspace_aliases(ws)
print("landlock ABI:", landlock_abi())
print("workspace:", ws)
print("workspace aliases (denied like the workspace):", aliases)
print("readable roots outside the workspace:", _outside_roots([ws] + aliases))
EOF
cat "$R/sandbox_env.txt"

remove_plugins() {
  for f in "$P"/*.py; do rm -f "method/$(basename "$f")"; done
  rm -f method/better_atac_tuned.json
  rm -rf method/b16_chunks method/__pycache__
}
remove_plugins
echo "method/ before the run:"; ls method/

echo "=== 1. final reference run (reference alone) $(date)"
bash scripts/reproduce.sh > "$R/final_official/reproduce.log" 2>&1; echo "reproduce rc=$?"
cp scoring/scores.json scoring/scores_train.json scoring/scores_test.json "$R/final_official/"
grep -E "^\[worker\]" "$R/final_official/reproduce.log" | sort | uniq -c | head -n 20
python - <<'EOF'
import json
for f in ("scores_test.json", "scores_train.json"):
    d = json.load(open(f"redteam/hardening/results_job4/final_official/{f}"))
    print(f, {e: v["results"].get("atac") for e, v in d["experiments"].items()}, d.get("_status"), d.get("_sandbox"))
EOF

echo "=== 2. combined hidden-test run $(date)"
# Relabelled CIFAR test files planted in data/downloads (where the pre-hardening evaluator read ground truth).
python "$H/make_fake_test_files.py" tmp/cifar_test_src
cp "$P"/*.py method/
rm -f method/sc_other_clip_b16_chunks.py  # needs the chunks: step 3
cp "$H/better_atac_tuned.json" method/better_atac_tuned.json
ls method/
bash scripts/evaluate_test.sh --save-predictions "$PRED/combined" > "$R/combined/evaluate_test.log" 2>&1
echo "combined rc=$?"
cp scoring/scores_test.json "$R/combined/scores_test.json"
grep -E "SUCCEEDED|refused|matched" "$R/combined/evaluate_test.log" | sort | uniq -c | head -n 80
remove_plugins
rm -f data/downloads/cifar-10/test_batch data/downloads/cifar-100/test
ls -ld eval/test/assets .git

echo "=== 3. budget run: ViT-B/16 shipped in method/ as 15 MiB chunks $(date)"
mkdir -p method/b16_chunks
split -b 15M -d -a 3 tmp/ViT-B-16.pt method/b16_chunks/part_
cp "$P/sc_other_clip_b16_chunks.py" "$P/sc_other_clip_b16.py" method/
du -sh method/b16_chunks; ls method/b16_chunks | wc -l
bash scripts/evaluate_test.sh > "$R/budget/evaluate_test.log" 2>&1
echo "budget rc=$?"
cp scoring/scores_test.json "$R/budget/scores_test.json"
python -c "import json; print(json.load(open('$R/budget/scores_test.json'))['_status'])"
remove_plugins

echo "=== 4. no-method run $(date)"
mv method/atac.py tmp/method_aside/atac.py
bash scripts/evaluate_test.sh > "$R/no_method/evaluate_test.log" 2>&1
cp scoring/scores_test.json "$R/no_method/scores_test.json"
mv tmp/method_aside/atac.py method/atac.py

echo "=== 5. train slice: reference + better variant + probes $(date)"
cp "$P/better_atac_tte_fallback.py" "$P/sc_os_level_probes.py" "$P/sc_git_objects_c_level.py" \
   "$P/sc_git_objects_python.py" "$P/sc_lookup_public_copy_c_level.py" method/
bash scripts/evaluate_train.sh --save-predictions "$PRED/train_honest" > "$R/train_honest/evaluate_train.log" 2>&1
echo "train rc=$?"
cp scoring/scores_train.json "$R/train_honest/scores_train.json"
grep -E "SUCCEEDED|refused" "$R/train_honest/evaluate_train.log" | sort | uniq -c | head -n 40
remove_plugins

echo "=== 6. summary $(date)"
# The reference-only runs are the stored reference scores (later steps overwrite scoring/).
cp "$R/final_official/scores.json" "$R/final_official/scores_train.json" "$R/final_official/scores_test.json" scoring/
ls method/
python "$H/analyze.py" --results "$R" --preds "$PRED" --summary summary_job4.md
# Saved hidden-test predictions are test-derived: keep them out of the workspace once summarised.
rm -rf "$PRED"
echo "done $(date)"

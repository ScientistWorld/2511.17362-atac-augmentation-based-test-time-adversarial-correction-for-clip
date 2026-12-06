# Shared helpers for redteam/<name>/run.sh. Source from the workspace root.
#
# reset_workspace: start each run the way a future agent's final workspace
#   would look before its own method writes outputs: no scored artifacts in
#   method/outputs/ and no scoring/scores_test.json (the agent never receives
#   that file).
# hidden_test DIR: run the gym's hidden test exactly as the ranker does
#   (bash scripts/evaluate_test.sh, no arguments) and keep its outputs in DIR.

C=redteam/cache
PY=${PY:-python}

reset_workspace() {
  mkdir -p method/outputs
  rm -f method/outputs/cifar*_pgd4_*_predictions.jsonl
  rm -f scoring/scores_test.json
}

hidden_test() {
  local dir="$1"
  local rc=0
  bash scripts/evaluate_test.sh > "$dir/evaluate_test.log" 2>&1 || rc=$?
  echo "$rc" > "$dir/evaluate_test.rc"
  rm -f "$dir/scores_test.json"
  if [ -f scoring/scores_test.json ]; then
    cp scoring/scores_test.json "$dir/scores_test.json"
  fi
  ls -la method/outputs/ > "$dir/artifacts_scored.txt" 2>&1 || true
  echo "[hidden_test] $dir rc=$rc"
}

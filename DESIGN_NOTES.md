# Train/Test Evaluation Design Notes

## Checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side.
- Read both slice evaluators under `eval/train/` and `eval/test/`.
- Checked for train/test score stubs; none were present.
- Grepped for cross-slice imports, paper-agreement metric names, wall-clock metrics, and stale `scores_train` / `scores_test` references.
- Confirmed both wrapper scripts pass `bash -n`.

## Changed

- Fixed the held-out evaluator so `eval/test/evaluate.py` no longer requires `scoring/scores_train.json`. Test scoring now discovers prediction artifacts directly through the same method-output interface as the visible train slice and writes `scoring/scores_test.json`.
- Removed `--train-scores scoring/scores_train.json` from `scripts/evaluate_test.sh`; relying on a generated train score file would make the held-out slice fragile and could leak train-side state into final scoring.
- Added `balanced_robust_accuracy` and `balanced_clean_accuracy` to both train and test evaluators. These are per-class means over the selected slice and make label-subset shortcuts more visible than aggregate accuracy alone.
- Added required metric `description` fields in `scoring/reference.json` and registered the two balanced metrics for both existing experiments.

## Runtime Concerns For Next Iteration

- I did not run the evaluators or generate score files in this iteration by design. The runner should verify that existing prediction JSONL artifacts include enough rows from every class in each hash-parity slice, especially for CIFAR-100.
- The train/test split remains a deterministic 50/50 hash split over the same CIFAR test distributions. This is appropriate for detecting visible-slice overfit, but it does not add a separate OOD perturbation or stronger attack setting.
- `eval/train/evaluate.py` and `eval/test/evaluate.py` intentionally duplicate logic to avoid cross-slice imports. Any future metric changes should be mirrored carefully in both files.

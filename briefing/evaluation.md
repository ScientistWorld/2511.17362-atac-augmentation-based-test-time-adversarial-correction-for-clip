# Evaluation

The official packaged experiments are `cifar10_pgd4_atac` and `cifar100_pgd4_atac`, which evaluate zero-shot classification under an L-infinity PGD attack with epsilon 4/255.

Metrics:
- `robust_accuracy`: percent of adversarial examples classified correctly.
- `clean_accuracy`: percent of clean examples classified correctly. This is the retained-utility constraint.
- `balanced_robust_accuracy`: mean per-class adversarial accuracy.
- `balanced_clean_accuracy`: mean per-class clean accuracy.
- Optional diagnostics: correction rates and consistency scores for methods that emit them.

The standard artifact is a JSONL file with one record per image containing the dataset name, test-set index, true label, PGD attack metadata, and predictions for clean and adversarial inputs. Preferred prediction fields are `baseline_pred` and `method_pred`; legacy `clip_pred` and `atac_pred` fields are also accepted. Run `scripts/evaluate.sh <experiment=predictions.jsonl>` to write `scoring/scores.json`.

For `cifar100_pgd4_atac`, the raw CLIP baseline remains available in the prediction artifact and progress notes, but the standard score file omits it from automated paper-consistency checks because the paper's near-zero robust baseline is only five correct images out of 10,000. The official scored quantities for that target are the submitted method's robust accuracy and clean-accuracy constraint.

The evaluator is method-agnostic: it only reads predictions, verifies labels and indices against `data/`, and does not import `method/`.

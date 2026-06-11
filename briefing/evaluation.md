# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

The official packaged experiments are `cifar10_pgd4_atac` and `cifar100_pgd4_atac`, which evaluate zero-shot classification under an L-infinity PGD attack with epsilon 4/255.

Metrics:
- `robust_accuracy`: percent of adversarial CIFAR-10 examples classified correctly.
- `clean_accuracy`: percent of clean CIFAR-10 examples classified correctly. This is the retained-utility constraint.
- `clean_correction_rate` and `adversarial_correction_rate`: diagnostic rates for methods that emit a correction decision.
- `clean_mean_tau` and `adversarial_mean_tau`: diagnostic consistency scores when available.

The standard artifact is a JSONL file with one record per image containing the true label and predictions for clean and adversarial inputs. Preferred prediction fields are `baseline_pred` and `method_pred`; legacy `clip_pred` and `atac_pred` fields are also accepted. Run `scripts/evaluate.sh <experiment=predictions.jsonl>` to write `scoring/scores.json`.

The evaluator is method-agnostic: it only reads predictions and does not import `method/`.

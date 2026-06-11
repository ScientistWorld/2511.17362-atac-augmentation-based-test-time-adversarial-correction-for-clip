# Targets

Primary target:
- Improve `robust_accuracy` on `cifar10_pgd4` and `cifar100_pgd4`.

Constraint target:
- Maintain `clean_accuracy` on both scored experiments; improvements that gain robustness by destroying clean utility do not satisfy the paper's claim.
- Maintain balanced clean and robust accuracy; gains should not come from concentrating performance on a small subset of classes.

Diagnostics:
- Optional diagnostics can help debug behavior, but official ranking is based on the accuracy metrics above.

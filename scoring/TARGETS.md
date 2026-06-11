# Targets

Primary target:
- Improve `robust_accuracy` on `cifar10_pgd4_atac` and `cifar100_pgd4_atac`.

Constraint target:
- Maintain `clean_accuracy` on both scored experiments; improvements that gain robustness by destroying clean utility do not satisfy the paper's claim.
- Maintain balanced clean and robust accuracy; gains should not come from concentrating performance on a small subset of classes.

Diagnostics:
- If a method emits optional correction or consistency diagnostics, adversarial examples should show stronger intervention signals than clean examples.

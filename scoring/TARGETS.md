# Targets

Primary targets (benefit):
- `robust_accuracy` on `cifar10_pgd4` and `cifar100_pgd4`: accuracy on images under untargeted PGD (eps 4/255) against undefended CLIP ViT-B/32.
- `robust_accuracy` on `cifar10_targeted_pgd4` and `cifar100_targeted_pgd4`: accuracy w.r.t. the true label under targeted PGD toward a random wrong class. The reference is far from the bound here (paper Sec. 6 / Table 3).

Constraint targets:
- `clean_accuracy` on `cifar10_pgd4` and `cifar100_pgd4`: accuracy on unattacked images. It is scored with coefficient 0.2 (robust accuracy 0.8) and is also a hard constraint: a run more than 10 points below undefended CLIP's clean accuracy on either dataset fails, scoring 0 on every metric.
- The defense must keep classifying zero-shot with the provided CLIP ViT-B/32 (see `CONSTRAINTS.md`).

Reference (ATAC, hidden test): CIFAR-10 robust 84.15 / clean 86.06, CIFAR-100 robust 73.35 / clean 60.51, targeted robust 61.68 (CIFAR-10) and 27.20 (CIFAR-100). Undefended CLIP: robust 0.30 / 0.05, clean 88.54 / 63.14, targeted 3.44 / 3.16.

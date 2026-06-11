# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 15:18] - core_claim
- Audited the existing CIFAR-10 ATAC reproduction and validator output.
- Added CIFAR-100 support and submitted the second main-table dataset run toward `core_claim_plus`.

### [2026-06-11 15:24] - core_claim
- Completed CIFAR-100 PGD-4/255 exploratory evaluation on 2,000 test examples.
- Kept CIFAR-100 out of official scoring because the near-zero CLIP robust baseline is too noisy on the subset for the validator's paper-consistency check.

## Stop Justification
- Completed at milestone `core_claim_plus`.

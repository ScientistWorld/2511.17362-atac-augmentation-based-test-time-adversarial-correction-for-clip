# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 15:10] - core_claim
- Ran ATAC on a 2,000-example CIFAR-10 PGD-4 setting with CLIP ViT-B/32.
- Reproduced the core trend: ATAC robust accuracy greatly exceeds undefended CLIP while retaining useful clean accuracy.

### [2026-06-11 15:33] - core_claim
- Added CIFAR-100 as a second official scored target using the same PGD-4 procedure.
- Prepared a full-test CIFAR-10/CIFAR-100 job; `core_claim_plus` is pending job completion.

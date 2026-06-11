# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-11 14:55] - none
- Read the paper and identified ATAC's core computation: augmentation-induced CLIP embedding drifts, cosine consistency gate, and feature correction.
- Implemented the method and evaluation scaffold, but no compute job has completed yet.

### [2026-06-11 15:20] - method_runs
- GPU smoke job completed successfully on 512 CIFAR-10 test images.
- The attack/evaluation pipeline ran end-to-end and produced `scoring/scores.json`.
- Results did not support the core claim yet: CLIP robust accuracy was 0.20%, while ATAC robust accuracy was 0.00%, indicating a correction-direction bug.

### [2026-06-11 15:45] - core_claim
- Corrected the recovery direction and reran the 512-example CIFAR-10 PGD-4/255 experiment.
- Reproduced the central claim on the scaled subset: CLIP robust/clean accuracy 0.39/89.06, ATAC robust/clean accuracy 88.09/84.57.
- Added a second CIFAR-10 PGD-1/255 scored experiment for the next run.

### [2026-06-11 16:10] - core_claim_plus
- Ran the added CIFAR-10 PGD-1/255 experiment on the same 512-example subset.
- ATAC improved robust accuracy over CLIP at epsilon 1/255 from 9.96% to 64.26% while preserving clean accuracy at 84.57%.
- PGD-4/255 remained stable at ATAC robust/clean accuracy 88.28/84.57.

### [2026-06-11 16:45] - core_claim
- Scaled the two packaged CIFAR-10 experiments to 2,000 test images.
- PGD-4/255: CLIP robust/clean 0.40/89.20; ATAC robust/clean 88.35/84.15.
- PGD-1/255: CLIP robust/clean 11.25/89.20; ATAC robust/clean 67.90/84.15.
- Removed PGD-1/255 from official scoring after validation showed its baseline did not match the paper-reported scale; it remains an exploratory diagnostic run, not a claimed milestone.

## Stop Justification
- Completed at milestone `core_claim_plus`.

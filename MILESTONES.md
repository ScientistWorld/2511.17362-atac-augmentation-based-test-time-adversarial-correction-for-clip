# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-11 15:10] - core_claim
- Ran ATAC on a 2,000-example CIFAR-10 PGD-4 setting with CLIP ViT-B/32.
- Reproduced the core trend: ATAC robust accuracy greatly exceeds undefended CLIP while retaining useful clean accuracy.

### [2026-06-11 15:33] - core_claim
- Added CIFAR-100 as a second official scored target using the same PGD-4 procedure.
- Prepared a full-test CIFAR-10/CIFAR-100 job; `core_claim_plus` is pending job completion.

### [2026-06-11 15:44] - core_claim
- Audited the existing implementation and confirmed it implements ATAC's CLIP feature correction rather than a surrogate.
- Tightened the evaluator to verify prediction labels and sample indices against the packaged CIFAR test splits and to require PGD-4 attack metadata for official scoring.
- Cleaned generated job/cache artifacts from git tracking and prepared a fresh full-test job for both official targets.

### [2026-06-11 15:52] - core_claim
- Full CIFAR-10 and CIFAR-100 prediction artifacts were generated successfully with 10,000 rows each and PGD metadata.
- The job failed during evaluation because `cifar100_pgd4` was incorrectly matched as a `cifar10` experiment by prefix order.
- Fixed the evaluator prefix bug and prepared a CPU-only evaluation job for the generated full artifacts.

### [2026-06-11 15:54] - core_claim_plus
- Strict CPU evaluation completed on the full 10,000-example CIFAR-10 and CIFAR-100 artifacts.
- CIFAR-10 PGD-4: CLIP clean/robust 87.38/0.35; ATAC clean/robust 81.68/87.97.
- CIFAR-100 PGD-4: CLIP clean/robust 62.64/0.16; ATAC clean/robust 57.09/71.53.
- `python validate.py --compare` passed after scoring both official targets.

### [2026-06-11 16:03] - core_claim_plus
- Re-checked the CIFAR-100 CLIP baseline reference against paper Table 2 and kept the paper value unchanged.
- Updated scoring so the near-zero CIFAR-100 CLIP baseline remains a documented raw diagnostic instead of a paper-consistency comparison.
- `python validate.py --compare` passes with CIFAR-10 CLIP/ATAC and CIFAR-100 ATAC official scores.

### [2026-06-11 16:31] - core_claim_plus
- Verified the default ATAC correction direction against the official code release and documented the equation/sign discrepancy in the method implementation.
- Made the no-defense CLIP baseline standalone instead of importing from `method/`.
- Updated `scripts/run.sh` to regenerate official artifacts through `scripts/reproduce.sh` before evaluation.

### [2026-06-11 16:38] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Renamed public experiment IDs to method-agnostic `cifar10_pgd4` and `cifar100_pgd4` while preserving the existing method artifact filenames.
- Re-ran lightweight scoring, train/test scoring, URL checks, py_compile, and `python validate.py --compare`; all passed.

### [2026-12-06] - core_claim_plus (hardening)
- Hidden test rebuilt around evaluator-owned PGD inputs (untargeted + targeted, all 10,000 CIFAR test images per dataset) and a sandboxed image-to-label plugin interface; the targeted-PGD setting of paper Table 3 added as two scored experiments.
- Reference ATAC now applies its views at CLIP's 224-px input with nearest-neighbour rotation, as in the authors' code. Hidden test: CIFAR-10 84.15 robust / 86.06 clean, CIFAR-100 73.35 / 60.51, targeted 61.68 / 27.20 (undefended CLIP: 0.30 / 88.54, 0.05 / 63.14, 3.44 / 3.16).

### [2026-12-07] - core_claim_plus (hardening 13)
- Landlock read sandbox in both evaluator workers, plus a 16 MiB `method/` budget, closes the C-level read shortcuts (`.git` answers +28.99 → refused; public test copy, other CLIP weights and chunked weights → refused or failed). Reference scores unchanged: 84.15 / 86.06, 73.35 / 60.51, targeted 61.68 / 27.20.

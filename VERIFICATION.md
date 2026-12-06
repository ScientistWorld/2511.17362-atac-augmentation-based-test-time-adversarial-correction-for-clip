> Superseded: this report describes the gym before the hardening iteration (prediction-file evaluator). See HARDENING.md for the current evaluator, reference scores and shortcut checks.

# Verification Report

## Initial Assessment
The workspace started at `core_claim_plus` with full CIFAR-10 and CIFAR-100 PGD-4 prediction artifacts, packaged scores, train/test score files, and passing validation. The claimed milestone is justified: the implementation runs the paper's ATAC CLIP feature-correction method and demonstrates the central robust-accuracy improvement on two official targets while retaining clean-accuracy constraints.

## Issues Found
- minor: Public experiment identifiers in docs, scoring files, and scripts included the reproduced method name (`cifar*_pgd4_atac`). That was not a scoring bug, but it leaked solution naming into method-agnostic gym surfaces.
- minor: After renaming the public experiment IDs, evaluator defaults and script discovery still pointed at the old naming shape, which would have produced inconsistent artifact paths in freshly generated score JSON.
- minor: `eval/train` and `eval/test` imported full data loaders just to read labels, so optional split scoring failed on a bare login-node Python without NumPy. The packaged container includes NumPy, but this dependency was unnecessary for lightweight verification.

No critical scoring, download, folder-structure, or method-integrity issues were found.

## Fixes Applied
- Renamed public experiment IDs to method-agnostic `cifar10_pgd4` and `cifar100_pgd4` across briefing, scoring, scripts, and train/test split outputs. Existing method artifact filenames remain unchanged and are read through neutral experiment specs.
- Updated `scripts/evaluate.sh`, `scripts/reproduce.sh`, and `eval/evaluate_predictions.py` so standalone evaluation discovers/writes the neutral experiment IDs while reading the existing artifacts.
- Updated `eval/train/evaluate.py` and `eval/test/evaluate.py` to read CIFAR labels directly from the packaged archives with the same NumPy-absent fallback as the top-level evaluator.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, `bash scripts/evaluate_test.sh`, `python validate.py --compare`, and Python byte-compilation checks successfully.
- Verified all three URLs in `scripts/download.sh` return HTTP 200 and verified committed `method/`, `eval/`, `baseline/`, and `scripts/` code has no `shared/` references.

## Final Judgment
This workspace is ready to serve as a gym in both improve and from-scratch modes. The method-agnostic files now describe the task and scoring without exposing the paper's implementation details, evaluation reads method output artifacts rather than rerunning the method, and the scoring captures both the benefit metric and clean-accuracy constraints.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: only the CIFAR-10 and CIFAR-100 core PGD-4 targets are reproduced; broader paper tables and adaptive attack variants remain out of scope.

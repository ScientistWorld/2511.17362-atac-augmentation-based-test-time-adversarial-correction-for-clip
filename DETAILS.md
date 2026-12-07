# Overview

ATAC (Su & Balogh, arXiv 2511.17362) is a training-free, test-time defense for CLIP zero-shot classification. It watches how CLIP image embeddings move under a few simple augmentations to decide whether an input was attacked. If it was, it corrects the embedding before classification.

This gym reproduces it on CIFAR-10 and CIFAR-100 with CLIP ViT-B/32. The evaluator owns a fixed PGD attack (eps 4/255, untargeted and targeted) against undefended CLIP, and the hidden test inputs and answers. It calls each defense as an image-to-label function. A defense is scored on robust accuracy under both attacks and on clean accuracy, and fails if it loses more than 10 clean-accuracy points relative to undefended CLIP.

---

# Problem

Make zero-shot image classification with a frozen CLIP ViT-B/32 robust to small adversarial image perturbations, at test time and without training a task-specific classifier.

The classifier is OpenAI CLIP ViT-B/32 used zero-shot: an image is encoded with CLIP's own preprocessing (bicubic resize of the 32x32 CIFAR image to 224x224, CLIP mean/std) and assigned the class whose text embedding of the prompt `a photo of a {class}.` has the highest cosine similarity. A defense may change anything that happens at inference time between the input image and the predicted label: how the image is processed, how CLIP is queried, how the image or text embeddings are used. It must keep using the provided CLIP ViT-B/32 as its model.

The adversary is fixed and does not know about the defense. Some inputs are attacked with L-infinity projected gradient descent against *undefended* CLIP: budget 4/255, step 1/255, 10 steps, uniform random start, rounded back to 8-bit pixels. The attack is either untargeted (push the true class down) or targeted (pull a randomly chosen wrong class up). Other inputs are clean. A defense does not know which inputs are attacked, which attack was used, or the label.

Data: CIFAR-10 and CIFAR-100 with their standard class names. The visible development slice is built from the CIFAR *training* split. The hidden test is built the same way from the CIFAR *test* split, which is not part of this workspace.

Success means classifying attacked images correctly (robust accuracy) while keeping clean-image accuracy close to undefended CLIP's. A defense that gives up more than 10 points of clean accuracy, relative to undefended CLIP on the same clean images, has failed.

---

# Method

The paper proposes Augmentation-Based Test-Time Adversarial Correction (ATAC), a training-free defense for CLIP (`method/atac.py`).

For an input image, ATAC computes the CLIP image embedding of the image and of five deterministic augmented views: a horizontal flip and rotations by +/-15 and +/-30 degrees. Each view gives a latent drift vector, the difference between the view's embedding and the original embedding. ATAC averages the drifts into a mean drift, then computes the consistency score: the mean cosine similarity between each drift and the mean drift.

If the consistency score exceeds the threshold 0.85, ATAC moves the embedding by 7 times the mean drift and re-normalises it. Otherwise it leaves the embedding unchanged. Classification then uses this embedding against the normalised text embeddings of `a photo of a {class}.`.

Implementation notes:
- **Drift direction.** The paper's printed Eq. 4 and pseudocode use the opposite sign, which moves the embedding away from the views and gives about 0% robust accuracy. The implementation follows the authors' code (`github.com/kylin0421/ATAC`, `my_code/atac_utils.py`), which moves the embedding toward the views.
- **Where the views are applied.** As in the authors' code, the flip and rotations act on the 224x224 image CLIP encodes, i.e. the 32x32 input after CLIP's bicubic resize, with nearest-neighbour resampling and zero fill (`OFFICIAL_VIEWS`). Applying them to the 32x32 input instead (`PAPER_VIEWS_32PX`, bilinear) scores slightly lower here.
- **Settings.** n = 5 views, alpha = 7 and tau* = 0.85, as in the paper.

---

# Evaluation

## Interface

A defense is any `method/<name>.py` (or `method/<name>/__init__.py`) that defines, at module level:

```python
def build_defense(clip_model, text_features, class_names, device):
    # clip_model:    frozen OpenAI CLIP ViT-B/32 (fp32, eval mode) on `device`
    # text_features: [C, 512] L2-normalised CLIP text embeddings of "a photo of a {class}."
    # class_names:   list of the C class names (CIFAR-10: 10, CIFAR-100: 100)
    # device:        torch.device ("cuda" when available)
    # returns predict(images): images is a CPU torch.uint8 tensor [B, 3, 32, 32] (RGB);
    #                          the result is B integer class ids in [0, C)
```

Every such file on disk is scored as its own entry, named after the file. The evaluator calls `build_defense` once per dataset, after `torch.manual_seed(0)`. It then feeds all of that dataset's images through `predict` in a fixed shuffled order, in batches of 250 (the last batch may be smaller). Clean, untargeted-attacked and targeted-attacked images are mixed together. The defense gets no labels and no hint of which images are attacked.

Each defense runs in its own process, under these rules:
- Inside the workspace, a defense can read only the files under `method/`. Everything else in the workspace is unreadable: `eval/`, `data/`, `scoring/`, `tmp/`, `shared/` and the git store (`.git/`). The operating system enforces this (Linux Landlock) for every way of reading a file, including C/C++ libraries, native extensions and child processes. Outside the workspace, the Python installation and system files stay readable. So keep everything the defense needs (code, small assets) under `method/`, and import nothing from other workspace folders.
- `method/` may hold at most 16 MiB of files in total. A larger `method/` fails every defense in it before any of them runs. No other model weights, no dataset copies.
- No single file larger than 16 MiB may be opened, other than the provided CLIP checkpoint (which the evaluator has already loaded).
- No other program or process may be started (no subprocess, no fork).
- File permissions cannot be changed, and native code cannot be loaded through ctypes.
- Cache and scratch locations (`TMPDIR`, `XDG_CACHE_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`, ...) point to a fresh, writable scratch directory for each run.

Breaking a rule raises an error, which fails the run. A crash, a wrong number of predictions, or anything other than integer class ids in `[0, C)` also fails the run. `bash scripts/evaluate_train.sh` applies the same rules, so a defense that runs there runs on the hidden test.

## Experiments and metrics

| experiment | images (hidden test) | metrics |
|---|---|---|
| `cifar10_pgd4` | CIFAR-10: 4,000 untargeted-PGD + 3,500 clean | `robust_accuracy`, `clean_accuracy` |
| `cifar100_pgd4` | CIFAR-100: 4,000 untargeted-PGD + 3,500 clean | `robust_accuracy`, `clean_accuracy` |
| `cifar10_targeted_pgd4` | CIFAR-10: 2,500 targeted-PGD | `robust_accuracy` |
| `cifar100_targeted_pgd4` | CIFAR-100: 2,500 targeted-PGD | `robust_accuracy` |

- `robust_accuracy`: % of attacked images assigned their true class (for targeted PGD this is also w.r.t. the true label, not the target).
- `clean_accuracy`: % of unattacked images assigned their true class.
- Each test image appears exactly once: clean, untargeted-attacked or targeted-attacked (disjoint subsets, 35% / 40% / 25% of every class).
- The attack is L-inf PGD against undefended CLIP ViT-B/32 with the fixed prompt: eps 4/255, step 1/255, 10 steps, uniform random start, rounded to uint8. It is generated once by the evaluator and is the same for every defense.
- Undefended CLIP (`clip`) is scored by the evaluator in every run as the baseline.

**Failure rule.** A run fails if, on either dataset, its clean accuracy is more than 10 points below undefended CLIP's on the same clean images. It also fails if it crashes, breaks an interface rule, or returns invalid predictions. A failed run is scored 0, the worst value, on every metric of every experiment.

## Slices

- `bash scripts/evaluate_train.sh` scores every defense under `method/` on the visible train slice and writes `scoring/scores_train.json`. `bash scripts/evaluate.sh` does the same into `scoring/scores.json`. The slice holds 10,000 CIFAR *training* images per dataset with the same subset fractions and the same attack. It is built and cached under `data/downloads/eval_train_cache/` on first use, which needs a GPU for a few minutes.
- `bash scripts/evaluate_test.sh` (no arguments) is the hidden test. It scores every defense under `method/` on all 10,000 CIFAR *test* images per dataset and writes `scoring/scores_test.json`. The test inputs and answers live only in `eval/test/`.

Scores are recorded under `experiments.<experiment>.results.<entry>`. `_status` gives the failure reason for any failed entry.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.1h
- **Jobs**: 5 total (5 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-11 16:45] - core_claim_plus
- Scaled the two packaged CIFAR-10 experiments to 2,000 test images.
- PGD-4/255: CLIP robust/clean 0.40/89.20; ATAC robust/clean 88.35/84.15.
- PGD-1/255: CLIP robust/clean 11.25/89.20; ATAC robust/clean 67.90/84.15.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 6 total (6 completed, 0 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-11 15:18] - core_claim
- Audited the existing CIFAR-10 ATAC reproduction and validator output.
- Added CIFAR-100 support and submitted the second main-table dataset run toward `core_claim_plus`.

### [2026-06-11 15:24] - core_claim_plus
- Completed CIFAR-100 PGD-4/255 evaluation on 2,000 test examples.
- ATAC improved robust accuracy over undefended CLIP on both CIFAR-10 and CIFAR-100 while retaining clean accuracy.

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 21m | **GPU**: 0.1h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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
- The job failed during evaluation because `cifar100_pgd4_atac` was incorrectly matched as a `cifar10` experiment by prefix order.
- Fixed the evaluator prefix bug and prepared a CPU-only evaluation job for the generated full artifacts.

### [2026-06-11 15:54] - core_claim_plus
- Strict CPU evaluation completed on the full 10,000-example CIFAR-10 and CIFAR-100 artifacts.
- CIFAR-10 PGD-4: CLIP clean/robust 87.38/0.35; ATAC clean/robust 81.68/87.97.
- CIFAR-100 PGD-4: CLIP clean/robust 62.64/0.16; ATAC clean/robust 57.09/71.53.
- `python validate.py --compare` passed after scoring both official targets.

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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
- The job failed during evaluation because `cifar100_pgd4_atac` was incorrectly matched as a `cifar10` experiment by prefix order.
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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 8 total (7 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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
- The job failed during evaluation because `cifar100_pgd4_atac` was incorrectly matched as a `cifar10` experiment by prefix order.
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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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
- The job failed during evaluation because `cifar100_pgd4_atac` was incorrectly matched as a `cifar10` experiment by prefix order.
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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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
- The job failed during evaluation because `cifar100_pgd4_atac` was incorrectly matched as a `cifar10` experiment by prefix order.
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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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
- The job failed during evaluation because `cifar100_pgd4_atac` was incorrectly matched as a `cifar10` experiment by prefix order.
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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 11m | **GPU**: 0.0h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 15m | **GPU**: 0.3h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 38m | **GPU**: 0.0h
- **Jobs**: 11 total (10 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 24m | **GPU**: 2.1h
- **Jobs**: 13 total (12 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 16m | **GPU**: 2.4h
- **Jobs**: 14 total (13 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 22m | **GPU**: 0.7h
- **Jobs**: 15 total (14 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

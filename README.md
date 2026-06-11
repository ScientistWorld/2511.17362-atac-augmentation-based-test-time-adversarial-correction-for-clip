# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

ATAC is a test-time defense for CLIP zero-shot classification. It uses how CLIP image embeddings move under simple augmentations to detect adversarially perturbed inputs and correct their embeddings before classification.

This workspace packages a core CIFAR-10 reproduction: generate 10-step PGD adversarial examples for CLIP ViT-B/32, run both undefended CLIP and ATAC, and score robust accuracy together with clean accuracy.

---

# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

<!-- What problem or challenge does this paper tackle? What gap in existing work does it address? -->

## Why It Matters

<!-- Why is this problem important? What would a good solution enable? Make it short -->

## Success Criteria

<!-- What would a successful solution look like? What properties should it have? This is about the goal, not the paper's specific approach. Make it short -->
# Problem

Evaluate zero-shot image classification robustness for CLIP-style vision-language models under small image-space adversarial perturbations.

The official scored task instance packaged here uses CIFAR-10 test images and the standard 10 class names. For each image, a method receives only the image and the class-name prompt set, then must output class predictions for both clean and adversarially perturbed inputs. The adversary is untargeted projected gradient descent under an L-infinity perturbation budget of 4/255, 10 attack steps, step size 1/255, and random start.

Success is measured by robust accuracy on adversarial examples while retaining useful clean accuracy. A valid method may alter inference-time processing or representations, but evaluation reads prediction artifacts and does not call method code.

---

# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

<!-- What is the paper's main contribution? -->

## Approach

<!-- How does the paper solve the problem? Key ideas, architecture, algorithm. -->

## Main Claims

<!-- What are the paper's central claims? Which are primary vs. secondary? -->
# Method

The paper proposes Augmentation-Based Test-Time Adversarial Correction (ATAC), a training-free defense for CLIP.

For an input image, ATAC computes the original CLIP image embedding and embeddings of five deterministic augmented views: horizontal flip and rotations by ±15 and ±30 degrees. It forms latent drift vectors from the original embedding to each augmented-view embedding, averages them into a mean drift, and computes the cosine consistency between each drift and the mean drift.

If the consistency score exceeds the threshold 0.85, ATAC corrects the original visual embedding by adding 7 times the mean drift and normalizing the result. If the score is below threshold, it leaves the original embedding unchanged. Classification then uses the corrected visual embedding against normalized CLIP text embeddings from prompts of the form `a photo of a {class}.`

The reproduced experiment uses the paper's CLIP ViT-B/32 backbone, PGD settings, ATAC threshold, correction step size, and augmentation set. The implementation follows the semantic recovery direction described in the prose. The paper's displayed equations and appendix pseudocode print the opposite drift sign; that variant is available as `--drift-direction paper-equation` for audit checks but does not reproduce the reported behavior.

---

# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

<!-- What metrics are used? How are they computed? What does higher/lower mean? -->

## Baselines and Targets

<!-- What performance levels exist as reference points? Include the paper's reported numbers as targets, and any standard baselines. A scientist agent should know what "good" looks like. -->

## Evaluation Protocol

<!-- How should evaluation be run? What data split, what conditions? Any important details about how to compare fairly (e.g., fixed seeds, specific test sets, averaging over runs). -->
# Evaluation

The official packaged experiment is `cifar10_pgd4_atac`, which evaluates zero-shot classification under an L-infinity PGD attack with epsilon 4/255.

Metrics:
- `robust_accuracy`: percent of adversarial CIFAR-10 examples classified correctly.
- `clean_accuracy`: percent of clean CIFAR-10 examples classified correctly. This is the retained-utility constraint.
- `clean_correction_rate` and `adversarial_correction_rate`: diagnostic rates for methods that emit a correction decision.
- `clean_mean_tau` and `adversarial_mean_tau`: diagnostic consistency scores when available.

The standard artifact is a JSONL file with one record per image containing the true label and predictions for clean and adversarial inputs. Run `scripts/evaluate.sh <predictions.jsonl>` to write `scoring/scores.json`.

The evaluator is method-agnostic: it only reads predictions and does not import `method/`.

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


---

# Reproduction Milestones

**Current: core_claim**

## Stop Justification
- Completed at milestone `core_claim_plus`.

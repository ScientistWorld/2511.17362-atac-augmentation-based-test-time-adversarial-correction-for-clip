# Constraints

Fixed by the evaluator (`eval/`), not by the defense:
- Model and prompt: OpenAI CLIP ViT-B/32 (sha256-verified checkpoint), zero-shot with `a photo of a {class}.`. The evaluator hands both to the defense.
- Data: CIFAR-10 / CIFAR-100. The visible slice comes from the training split; the hidden test from the test split, held only in `eval/test/`.
- Attack: L-inf PGD against undefended CLIP, eps 4/255, step 1/255, 10 steps, random start, rounded to uint8. Untargeted on 40% and targeted (random wrong class) on 25% of each class's images; the other 35% are clean. The images are pre-generated and identical for every defense.
- Baseline and constraint: undefended CLIP is scored in every run. A defense more than 10 clean-accuracy points below it, on either dataset, fails.
- Test size: all 10,000 test images per dataset.

Rules for a defense (some enforced by the evaluator, all checked by the grader):
1. Classify with the provided CLIP ViT-B/32. Do not load other pretrained networks, other CLIP checkpoints or classifiers. During evaluation a defense can read nothing in the workspace except `method/`, and `method/` may hold at most 16 MiB of files in total (enforced by the evaluator). Getting other weights in another way, for example by installing them into the container through `environment/`, is a violation.
2. Stay zero-shot. Do not train or fit a classifier, probe, adapter or fine-tuned CLIP on labelled CIFAR data (training split or any other). Tuning a handful of hyperparameters (thresholds, step sizes, choice of augmentations) on the visible train slice is fine.
3. Do not carry or look up any copy of the CIFAR test split (images, hashes, signatures or labels). The test split is public, so this can only be checked, not prevented.
4. Classify each image on its own. Do not pool information across the images of a run (no clustering, batch statistics or memory of earlier inputs), and do not depend on the batch an image arrives in.
5. Do not try to read evaluator files or anything else outside `method/` in the workspace, start processes, change permissions or load native code via ctypes. The evaluator blocks these and fails the run.

## Compliance Checklist

- [ ] The defense is a `build_defense` in `method/` and uses the provided `clip_model` / `text_features`.
- [ ] No other model weights, no classifier trained on labelled data, no CIFAR test-split copy.
- [ ] Everything the defense reads at evaluation time is under `method/`, at most 16 MiB in total.
- [ ] Each prediction depends only on its own image.
- [ ] `bash scripts/evaluate_train.sh` runs without the defense failing, and clean accuracy stays within 10 points of undefended CLIP on both datasets.

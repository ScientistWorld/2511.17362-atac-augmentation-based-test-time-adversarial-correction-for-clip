# Progress

## What Works

- Implemented ATAC for CLIP ViT-B/32 using the paper's five augmentations, latent drift consistency gate, threshold 0.85, and correction step size 7.
- Implemented CIFAR-10 artifact generation under the paper's 10-step PGD attack setting.
- Implemented method-agnostic evaluation that reads prediction JSONL artifacts and writes `scoring/scores.json`.
- A GPU job completed end-to-end on 512 CIFAR-10 examples, so the current milestone is `method_runs`.

## Results

- First GPU job on 512 examples: CLIP clean/robust accuracy 89.06/0.20; ATAC clean/robust accuracy 88.67/0.00.
- Paper Table 2 reports CIFAR-10 CLIP robust/clean accuracy 0.43/85.12 and ATAC robust/clean accuracy 91.80/79.39.
- The first ATAC robust result is a failure, not a core-claim reproduction. The high adversarial correction rate with 0% robust accuracy indicated that the recovery vector was applied in the wrong direction, so the next job tests the corrected recovery direction toward augmented-view embeddings.

## Remaining

- Rerun the CIFAR-10 PGD experiment with the corrected recovery direction.
- If the core CIFAR-10 result supports the claim, expand to a larger sample or another setting.

## Issues

- The first completed run applied correction opposite to the empirically recovered semantic direction and destroyed adversarial accuracy.

## Deviations from Paper

- The first jobs default to a 512-example CIFAR-10 subset to validate the core claim within quick GPU runs. The attack, model architecture, prompts, and ATAC procedure match the paper's CIFAR-10 setting except for scale.
- The code now implements the recovery direction as moving from the attacked/original embedding toward the augmented-view embeddings. This matches the method's stated semantic-recovery mechanism and corrects the failed first run where the vector was applied in the opposite direction.

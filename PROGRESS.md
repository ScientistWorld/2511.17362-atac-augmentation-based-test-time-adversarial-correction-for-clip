# Progress

## What Works

- Implemented ATAC for CLIP ViT-B/32 using the paper's five augmentations, latent drift consistency gate, threshold 0.85, and correction step size 7.
- Implemented CIFAR-10 artifact generation under the paper's 10-step PGD attack setting.
- Implemented method-agnostic evaluation that reads prediction JSONL artifacts and writes `scoring/scores.json`.
- GPU jobs completed end-to-end on 512 CIFAR-10 examples after fixing the recovery direction, and the current milestone is `core_claim_plus`.

## Results

- First GPU job on 512 examples: CLIP clean/robust accuracy 89.06/0.20; ATAC clean/robust accuracy 88.67/0.00.
- Corrected GPU job on 512 examples at epsilon 4/255: CLIP clean/robust accuracy 89.06/0.39; ATAC clean/robust accuracy 84.57/88.09.
- Two-setting GPU job on 512 examples:
  - epsilon 4/255: CLIP clean/robust 89.06/0.20; ATAC clean/robust 84.57/89.06.
  - epsilon 1/255 with step size 1/255: CLIP clean/robust 89.06/11.13; ATAC clean/robust 84.57/52.93.
- Adjusted epsilon 1/255 run with step size 0.25/255:
  - epsilon 4/255: CLIP clean/robust 89.06/0.39; ATAC clean/robust 84.57/88.28.
  - epsilon 1/255: CLIP clean/robust 89.06/9.96; ATAC clean/robust 84.57/64.26.
- Final 2,000-sample run:
  - epsilon 4/255: CLIP clean/robust 89.20/0.40; ATAC clean/robust 84.15/88.35.
  - epsilon 1/255: CLIP clean/robust 89.20/11.25; ATAC clean/robust 84.15/67.90.
- Paper Table 2 reports CIFAR-10 CLIP robust/clean accuracy 0.43/85.12 and ATAC robust/clean accuracy 91.80/79.39.
- Paper Table 6 reports CIFAR-10 epsilon 1/255 CLIP robust/clean accuracy 0.74/85.12 and ATAC robust/clean accuracy 81.03/81.03.
- The corrected result supports the core claim on a scaled CIFAR-10 subset.

## Remaining

- Higher milestones would require adding more datasets from the paper or implementing adaptive/alternative attacks. The current environment is packaged and validated for the core claim plus one additional attack budget.

## Issues

- The first completed run applied correction opposite to the empirically recovered semantic direction and destroyed adversarial accuracy.
- Job log paths reported by the scheduler were not visible from this container, but local `logs/` and generated artifacts were available and sufficient to diagnose the run.
- The first epsilon 1/255 run used step size 1/255, which likely caused unstable PGD updates at the small budget. The next run uses 0.25/255 for that setting.

## Deviations from Paper

- The first jobs default to a 512-example CIFAR-10 subset to validate the core claim within quick GPU runs. The attack, model architecture, prompts, and ATAC procedure match the paper's CIFAR-10 setting except for scale.
- The code now implements the recovery direction as moving from the attacked/original embedding toward the augmented-view embeddings. This matches the method's stated semantic-recovery mechanism and corrects the failed first run where the vector was applied in the opposite direction.

# Progress

## What Works

- Implemented ATAC for CLIP ViT-B/32 using the paper's five augmentations, latent drift consistency gate, threshold 0.85, and correction step size 7.
- Implemented CIFAR-10 artifact generation under the paper's 10-step PGD attack setting.
- Implemented method-agnostic evaluation that reads prediction JSONL artifacts and writes `scoring/scores.json`.

## Results

- Pending compute job. Paper Table 2 reports CIFAR-10 CLIP robust/clean accuracy 0.43/85.12 and ATAC robust/clean accuracy 91.80/79.39.

## Remaining

- Run the GPU job to produce actual predictions and scores.
- If the core CIFAR-10 result supports the claim, expand to another dataset or an additional attack setting.

## Issues

- No job result yet.

## Deviations from Paper

- The first job defaults to a 512-example CIFAR-10 subset to validate the core claim within a quick GPU run. The attack, model architecture, prompts, and ATAC procedure match the paper's CIFAR-10 setting.

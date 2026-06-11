# Progress

## What Works

- Implemented ATAC for CLIP ViT-B/32 using the paper's five augmentations, latent drift consistency gate, threshold 0.85, and correction step size 7.
- Implemented CIFAR-10 artifact generation under the paper's 10-step PGD attack setting.
- Added CIFAR-100 artifact generation and scoring for the same PGD setting as a second official target.
- Implemented method-agnostic evaluation that reads prediction JSONL artifacts and writes `scoring/scores.json`.
- GPU jobs completed end-to-end on CIFAR-10 and CIFAR-100 after fixing the recovery direction, and the current validated milestone is `core_claim`.
- The official code release at `https://github.com/kylin0421/ATAC` confirms the implemented correction direction: it computes `f_adv - f_aug` drifts and applies `f_adv - alpha * mean_drift`, equivalent to moving toward augmented-view embeddings.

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
- Paper Table 2 reports CIFAR-10 CLIP robust/clean accuracy 0.43/85.12 and ATAC robust/clean accuracy 91.80/79.39.
- CIFAR-100 2,000-sample run:
  - epsilon 4/255: CLIP clean/robust 63.25/0.20; ATAC clean/robust 57.80/71.55.
- Paper Table 2 reports CIFAR-100 CLIP robust/clean accuracy 0.05/57.14 and ATAC robust/clean accuracy 86.27/52.65.
- CIFAR-100 is now included as a second official target; the current artifact uses 2,000 examples and a full-test job is being submitted to replace it.
- The corrected CIFAR-10 result supports the core claim.
- The epsilon 1/255 exploratory run produced CLIP clean/robust 89.20/11.25 and ATAC clean/robust 84.15/67.90. Because the baseline robust accuracy is far from the paper's reported 0.74, this setting is excluded from official scoring until the attack protocol mismatch is resolved.

## Remaining

- The next job runs full CIFAR-10 and CIFAR-100 test splits for the official PGD-4 setting and writes fresh artifacts with attack metadata. If it succeeds, the workspace can move to `core_claim_plus`.
- Higher milestones after that would require adding more Table 2 datasets, resolving the epsilon 1/255 protocol mismatch, or implementing adaptive/alternative attacks.

## Issues

- The first completed run applied correction opposite to the empirically recovered semantic direction and destroyed adversarial accuracy.
- Job log paths reported by the scheduler were not visible from this container, but local `logs/` and generated artifacts were available and sufficient to diagnose the run.
- The epsilon 1/255 setting improved over baseline but failed validation because the reproduced CLIP baseline was more than 10x away from the paper-reported baseline; it is retained only as an exploratory artifact, not an official target.
- The audit found that older prediction artifacts did not record attack metadata. New artifacts include PGD settings, and the official evaluator now requires the expected PGD-4 metadata while also checking labels and indices against the packaged CIFAR test splits.
- `README.md` and `manifest.json` are bind-mounted from `/dev/null` in this workspace and cannot be replaced from inside the container. The tracked repository versions are left untouched; reproduction deliverables are in the standard briefing, method, eval, scoring, scripts, and environment directories.

## Deviations from Paper

- The first jobs default to a 512-example CIFAR-10 subset to validate the core claim within quick GPU runs. The attack, model architecture, prompts, and ATAC procedure match the paper's CIFAR-10 setting except for scale.
- The official reproduced run uses the recovery direction from the paper's prose: moving from the attacked/original embedding toward the augmented-view embeddings. The printed Eq. 4 and appendix pseudocode use the opposite sign; that variant was tested first and failed to reproduce the claim. `method/atac_clip.py` keeps `--drift-direction paper-equation` for auditability, while the default `recovery` setting is the one that matches the reported behavior.

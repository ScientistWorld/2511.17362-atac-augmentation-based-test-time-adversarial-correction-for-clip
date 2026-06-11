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

The reproduced experiments use the paper's CLIP ViT-B/32 backbone, PGD settings, ATAC threshold, correction step size, and augmentation set. The implementation follows the semantic recovery direction used by the official code release at `https://github.com/kylin0421/ATAC`: it averages drifts from the adversarial/original embedding to augmented-view embeddings and moves the embedding toward those views. The paper's displayed equations and appendix pseudocode print the opposite drift sign; that variant is available as `--drift-direction paper-equation` for audit checks but does not reproduce the reported behavior.

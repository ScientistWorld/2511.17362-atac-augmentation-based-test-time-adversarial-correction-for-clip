# Method

The paper proposes Augmentation-Based Test-Time Adversarial Correction (ATAC), a training-free defense for CLIP (`method/atac.py`).

For an input image, ATAC computes the CLIP image embedding of the image and of five deterministic augmented views: a horizontal flip and rotations by +/-15 and +/-30 degrees. Each view gives a latent drift vector, the difference between the view's embedding and the original embedding. ATAC averages the drifts into a mean drift, then computes the consistency score: the mean cosine similarity between each drift and the mean drift.

If the consistency score exceeds the threshold 0.85, ATAC moves the embedding by 7 times the mean drift and re-normalises it. Otherwise it leaves the embedding unchanged. Classification then uses this embedding against the normalised text embeddings of `a photo of a {class}.`.

Implementation notes:
- **Drift direction.** The paper's printed Eq. 4 and pseudocode use the opposite sign, which moves the embedding away from the views and gives about 0% robust accuracy. The implementation follows the authors' code (`github.com/kylin0421/ATAC`, `my_code/atac_utils.py`), which moves the embedding toward the views.
- **Where the views are applied.** As in the authors' code, the flip and rotations act on the 224x224 image CLIP encodes, i.e. the 32x32 input after CLIP's bicubic resize, with nearest-neighbour resampling and zero fill (`OFFICIAL_VIEWS`). Applying them to the 32x32 input instead (`PAPER_VIEWS_32PX`, bilinear) scores slightly lower here.
- **Settings.** n = 5 views, alpha = 7 and tau* = 0.85, as in the paper.

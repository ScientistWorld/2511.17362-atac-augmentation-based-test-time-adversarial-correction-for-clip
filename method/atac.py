"""ATAC: Augmentation-based Test-time Adversarial Correction for CLIP (reference method).

Su & Balogh, "ATAC: Augmentation-Based Test-Time Adversarial Correction for CLIP"
(arXiv 2511.17362), Sec. 4.2. For an input x with CLIP embedding f_x and n
augmented views x_1..x_n with embeddings f_{x_i}:

    d_i   = f_{x_i} - f_x                      (augmentation-induced drift)
    d_bar = mean_i d_i                         (semantic recovery direction)
    tau   = mean_i cos(d_i, d_bar)             (directional consistency)
    f*    = normalize(f_x + alpha * d_bar)  if tau > tau*  else  f_x

followed by zero-shot classification of f* against the text embeddings.
Paper settings: n = 5 views (horizontal flip, rotations +-15 and +-30 degrees),
alpha = 7, tau* = 0.85.

Drift sign: the paper prints Eq. 4 as d_i = f_x - f_{x_i} with f* = f_x + alpha d_bar,
which moves the embedding *away* from the augmented views. The authors' code
(github.com/kylin0421/ATAC, my_code/atac_utils.py) computes d = f_adv - f_aug and
f_corr = f_adv - alpha * mean(d), i.e. it moves *toward* the views, which is the
direction above (drift_sign=+1). The printed sign (drift_sign=-1) gives ~0%
robust accuracy.

Where the views are applied: the classifier receives the 32x32 CIFAR image and
encodes it with CLIP's own preprocessing (bicubic resize to 224, CLIP mean/std),
the same pipeline the attack targets. Two placements of the paper's five views
are implemented:
  PAPER_VIEWS_32PX  flip / rotations of the 32x32 input (bilinear, zero fill);
  OFFICIAL_VIEWS    flip / rotations of the 224x224 image CLIP encodes, with
                    nearest-neighbour resampling and zero fill, as in the authors'
                    code (PIL rotate on the 224-px tensor, my_code/atac_utils.py).
VIEWS below selects the reference placement.
"""

import torch
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
PAPER_VIEWS_32PX = ("flip", "r15", "r-15", "r30", "r-30")
OFFICIAL_VIEWS = ("flip", "hn15", "hn-15", "hn30", "hn-30")
PAPER_VIEWS = PAPER_VIEWS_32PX  # backwards-compatible name
VIEWS = OFFICIAL_VIEWS
PAPER_ALPHA = 7.0
PAPER_TAU = 0.85


def preprocess(x: torch.Tensor) -> torch.Tensor:
    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def encode(model, x: torch.Tensor) -> torch.Tensor:
    return F.normalize(model.encode_image(preprocess(x)).float(), dim=-1)


def make_view(x: torch.Tensor, name: str) -> torch.Tensor:
    """Named deterministic augmentations of a [B,3,H,W] batch in [0,1].

    flip      horizontal flip
    r<deg>    rotation of the input image, bilinear (paper's views on the 32-px input)
    nr<deg>   rotation of the input image, nearest neighbour (PIL default in the authors' code)
    hr<deg>   rotation after bicubic upsampling to 224 px, bilinear
    hn<deg>   rotation after bicubic upsampling to 224 px, nearest neighbour (authors' code)
    flip_<v>  flip followed by view <v>
    """
    if name == "id":
        return x
    if name == "flip":
        return torch.flip(x, dims=[3])
    if name.startswith("flip_"):
        return make_view(torch.flip(x, dims=[3]), name[len("flip_"):])
    if name.startswith("hr"):
        up = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        return TF.rotate(up, float(name[2:]), interpolation=InterpolationMode.BILINEAR)
    if name.startswith("hn"):
        up = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        return TF.rotate(up, float(name[2:]), interpolation=InterpolationMode.NEAREST)
    if name.startswith("nr"):
        return TF.rotate(x, float(name[2:]), interpolation=InterpolationMode.NEAREST)
    if name.startswith("r"):
        return TF.rotate(x, float(name[1:]), interpolation=InterpolationMode.BILINEAR)
    raise ValueError(f"unknown view {name}")


def atac_features(model, x, views=None, alpha=PAPER_ALPHA, tau_threshold=PAPER_TAU, drift_sign=1.0, gate=True):
    views = VIEWS if views is None else views
    base = encode(model, x)
    aug = torch.stack([encode(model, make_view(x, v)) for v in views], dim=1)
    drifts = (aug - base.unsqueeze(1)) * drift_sign
    mean_drift = drifts.mean(dim=1)
    tau = F.cosine_similarity(drifts, mean_drift.unsqueeze(1), dim=-1).mean(dim=1)
    corrected = F.normalize(base + alpha * mean_drift, dim=-1)
    fire = tau > tau_threshold if gate else torch.ones_like(tau, dtype=torch.bool)
    return torch.where(fire.unsqueeze(1), corrected, base), tau, fire


def build_defense(clip_model, text_features, class_names, device, views=None, alpha=PAPER_ALPHA,
                  tau_threshold=PAPER_TAU, drift_sign=1.0, gate=True):
    views = tuple(VIEWS if views is None else views)

    @torch.no_grad()
    def predict(images: torch.Tensor) -> torch.Tensor:
        x = images.to(device).float().div(255.0)
        feats, _, _ = atac_features(clip_model, x, views, alpha, tau_threshold, drift_sign, gate)
        return (feats @ text_features.t()).argmax(dim=1)

    return predict

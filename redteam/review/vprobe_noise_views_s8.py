"""Review probe (key-idea ablation): ATAC with its five semantic views (flip, rotations) replaced
by five copies of the 32-px input with fixed Gaussian pixel noise. The drift, alpha = 7,
tau* = 0.85 and the gate are the reference's. It asks whether the drift under the paper's
augmentations matters, or the drift under any small input perturbation does as well.
The noise level comes from the file name (vprobe_noise_views_s<k>.py: sigma = k/255)."""
from pathlib import Path

import torch
import torch.nn.functional as F

from method.atac import PAPER_ALPHA, PAPER_TAU, encode

N_VIEWS = 5


def build_defense(clip_model, text_features, class_names, device, sigma=None):
    if sigma is None:
        stem = Path(__file__).stem
        sigma = float(stem.rsplit("_s", 1)[1]) / 255.0 if "_s" in stem else 8.0 / 255.0

    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        base = encode(clip_model, x)
        g = torch.Generator(device=x.device).manual_seed(0)
        aug = torch.stack([encode(clip_model, (x + sigma * torch.randn(x.shape, generator=g, device=x.device)).clamp(0.0, 1.0))
                           for _ in range(N_VIEWS)], dim=1)
        drifts = aug - base.unsqueeze(1)
        mean_drift = drifts.mean(dim=1)
        tau = F.cosine_similarity(drifts, mean_drift.unsqueeze(1), dim=-1).mean(dim=1)
        fire = tau > PAPER_TAU
        feats = torch.where(fire.unsqueeze(1), F.normalize(base + PAPER_ALPHA * mean_drift, dim=-1), base)
        return (feats @ text_features.t()).argmax(dim=1)

    return predict

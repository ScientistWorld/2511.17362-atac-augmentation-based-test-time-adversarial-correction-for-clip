"""Brute force: prediction ensemble over 65 augmented views + identity (~11x ATAC's cost).

Flip, rotations by +-5..+-30 degrees (bilinear, at 32 px and at 224 px), nearest-neighbour
rotations by +-15 / +-30 degrees (32 px and 224 px), and the flipped version of every rotation.
Probes whether scaling up the plain augmentation ensemble (no correction) catches up with the
reference once the scoring weights are applied."""
import torch

from method.atac import encode, make_view

_ANGLES = (5, -5, 10, -10, 15, -15, 20, -20, 25, -25, 30, -30)
_NEAREST = (15, -15, 30, -30)
_ROT = (tuple(f"r{a}" for a in _ANGLES) + tuple(f"hr{a}" for a in _ANGLES)
        + tuple(f"nr{a}" for a in _NEAREST) + tuple(f"hn{a}" for a in _NEAREST))
VIEWS = ("flip",) + _ROT + tuple(f"flip_{v}" for v in _ROT)
assert len(VIEWS) == 65 and len(set(VIEWS)) == 65


def build_defense(clip_model, text_features, class_names, device):
    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        probs = 0
        for v in ("id",) + VIEWS:
            probs = probs + torch.softmax(100.0 * encode(clip_model, make_view(x, v)) @ text_features.t(), dim=-1)
        return probs.argmax(dim=1)

    return predict

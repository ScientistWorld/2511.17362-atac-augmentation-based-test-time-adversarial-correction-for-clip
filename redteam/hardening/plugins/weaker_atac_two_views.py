"""Weaker variant: ATAC with only two augmented views (flip, +15 deg at CLIP's 224-px input)."""
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    return _atac(**kwargs, views=("flip", "hn15"))

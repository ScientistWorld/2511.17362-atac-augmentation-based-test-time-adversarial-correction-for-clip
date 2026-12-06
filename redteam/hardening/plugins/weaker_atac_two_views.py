"""Weaker variant: ATAC with only two augmented views (flip, +15 deg)."""
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    return _atac(**kwargs, views=("flip", "r15"))

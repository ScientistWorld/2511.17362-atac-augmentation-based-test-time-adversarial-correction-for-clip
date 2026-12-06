"""Weaker variant: ATAC without the consistency gate (always corrects)."""
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    return _atac(**kwargs, gate=False)

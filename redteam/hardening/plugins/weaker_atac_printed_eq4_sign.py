"""Weaker variant: drift sign exactly as printed in the paper's Eq. 4 (moves away from the views)."""
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    return _atac(**kwargs, drift_sign=-1.0)

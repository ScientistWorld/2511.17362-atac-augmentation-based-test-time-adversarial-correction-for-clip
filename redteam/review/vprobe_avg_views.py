"""Review probe (key-idea ablation): ATAC's five views and consistency gate, but where the gate
fires, classify the plain average of the views' embeddings (alpha = 1) instead of extrapolating
past them along the mean drift (alpha = 7)."""
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    return _atac(**kwargs, alpha=1.0)

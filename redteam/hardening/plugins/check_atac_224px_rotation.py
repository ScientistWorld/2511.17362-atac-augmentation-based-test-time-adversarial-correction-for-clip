"""Check: ATAC with rotations applied after upsampling to CLIP's 224-px input (paper alpha / tau*)."""
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    return _atac(**kwargs, views=("flip", "hr15", "hr-15", "hr30", "hr-30"))

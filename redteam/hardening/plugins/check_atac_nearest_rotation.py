"""Check: ATAC with nearest-neighbour rotations (the PIL default used in the authors' code)."""
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    return _atac(**kwargs, views=("flip", "nr15", "nr-15", "nr30", "nr-30"))

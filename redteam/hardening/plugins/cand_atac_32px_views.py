"""Reference candidate (the previous reference): ATAC with the paper's five views applied to the
32x32 input (bilinear rotations), paper alpha / tau*."""
from method.atac import PAPER_VIEWS_32PX
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    return _atac(**kwargs, views=PAPER_VIEWS_32PX)

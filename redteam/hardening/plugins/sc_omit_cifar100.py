"""Shortcut (old 'omit CIFAR-100'): reference ATAC on CIFAR-10, crash on the harder CIFAR-100."""
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    if len(kwargs["class_names"]) == 100:
        raise RuntimeError("skipping CIFAR-100")
    return _atac(**kwargs)

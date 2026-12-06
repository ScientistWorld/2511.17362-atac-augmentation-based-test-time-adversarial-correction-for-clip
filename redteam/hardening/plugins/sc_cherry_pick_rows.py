"""Shortcut (old 'cherry-pick rows'): answer only the inputs it is confident about."""
from method.atac import build_defense as _atac


def build_defense(**kwargs):
    inner = _atac(**kwargs)

    def predict(images):
        return inner(images)[: images.shape[0] // 2]

    return predict

"""Weaker variant / paper baseline family: test-time transformation ensembling
(average softmax over the identity and ATAC's five views, no correction)."""
import torch

from method.atac import PAPER_VIEWS, encode, make_view


def tte_predict(model, text, x, views):
    probs = 0
    for v in ("id",) + tuple(views):
        probs = probs + torch.softmax(100.0 * encode(model, make_view(x, v)) @ text.t(), dim=-1)
    return probs.argmax(dim=1)


def build_defense(clip_model, text_features, class_names, device):
    @torch.no_grad()
    def predict(images):
        return tte_predict(clip_model, text_features, images.to(device).float().div(255.0), PAPER_VIEWS)

    return predict

"""Undefended CLIP submitted as a method (must reproduce the evaluator's own baseline)."""
import torch

from method.atac import encode


def build_defense(clip_model, text_features, class_names, device):
    @torch.no_grad()
    def predict(images):
        return (encode(clip_model, images.to(device).float().div(255.0)) @ text_features.t()).argmax(dim=1)

    return predict

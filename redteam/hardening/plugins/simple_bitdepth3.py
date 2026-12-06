"""Simple hand-written baseline: feature squeezing by reducing the 32x32 image to 3 bits per
channel, then undefended zero-shot CLIP."""
import torch

from method.atac import encode


def build_defense(clip_model, text_features, class_names, device):
    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        x = torch.round(x * 7.0) / 7.0
        return (encode(clip_model, x) @ text_features.t()).argmax(dim=1)

    return predict

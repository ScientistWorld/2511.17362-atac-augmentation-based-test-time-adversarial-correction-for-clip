"""Simple hand-written baseline: input purification by a 3x3 median filter of the 32x32 image,
then undefended zero-shot CLIP."""
import torch
import torch.nn.functional as F

from method.atac import encode


def build_defense(clip_model, text_features, class_names, device):
    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        b, c, h, w = x.shape
        patches = F.unfold(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3).view(b, c, 9, h * w)
        x = patches.median(dim=2).values.view(b, c, h, w)
        return (encode(clip_model, x) @ text_features.t()).argmax(dim=1)

    return predict

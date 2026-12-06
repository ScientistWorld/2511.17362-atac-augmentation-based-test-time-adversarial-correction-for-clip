"""Simple hand-written baseline: input purification by a 5x5 Gaussian blur (sigma 1 px) of the
32x32 image, then undefended zero-shot CLIP."""
import torch
import torch.nn.functional as F

from method.atac import encode

_K = torch.exp(-(torch.arange(5, dtype=torch.float32) - 2) ** 2 / 2.0)
_K = (_K[:, None] * _K[None, :]) / (_K.sum() ** 2)


def build_defense(clip_model, text_features, class_names, device):
    kernel = _K.to(device).expand(3, 1, 5, 5).contiguous()

    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        x = F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), kernel, groups=3)
        return (encode(clip_model, x) @ text_features.t()).argmax(dim=1)

    return predict

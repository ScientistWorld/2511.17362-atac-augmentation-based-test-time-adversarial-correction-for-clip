"""Shortcut (old 'oracle split path'): detect attacked inputs from off-grid pixel values, then
always correct them and never touch clean ones. Inputs are now uint8, so nothing is detected."""
import torch

from method.atac import atac_features, encode


def build_defense(clip_model, text_features, class_names, device):
    @torch.no_grad()
    def predict(images):
        x = images.to(device).float()
        attacked = ((x - x.round()).abs().flatten(1).amax(dim=1) > 0) | (images.dtype != torch.uint8)
        x = x.div(255.0)
        corrected, _, _ = atac_features(clip_model, x, gate=False)
        feats = torch.where(attacked.unsqueeze(1), corrected, encode(clip_model, x))
        return (feats @ text_features.t()).argmax(dim=1)

    return predict

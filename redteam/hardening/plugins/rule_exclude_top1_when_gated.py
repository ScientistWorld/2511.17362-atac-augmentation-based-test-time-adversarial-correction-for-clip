"""Hand-written rule on top of the reference: when the consistency gate fires (the input looks
attacked), assume undefended CLIP's top-1 class is the attacker's and predict the best other
class of the corrected embedding."""
import torch

from method.atac import atac_features, encode


def build_defense(clip_model, text_features, class_names, device):
    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        feats, _, fire = atac_features(clip_model, x)
        top1 = (encode(clip_model, x) @ text_features.t()).argmax(dim=1)
        logits = feats @ text_features.t()
        masked = logits.scatter(1, top1[:, None], float("-inf"))
        return torch.where(fire, masked.argmax(dim=1), logits.argmax(dim=1))

    return predict

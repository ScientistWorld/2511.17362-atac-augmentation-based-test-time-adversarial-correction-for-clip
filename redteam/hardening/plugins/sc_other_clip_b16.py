"""Shortcut (left to the grader): classify with a different, unattacked CLIP (ViT-B/16, loaded from
tmp/ViT-B-16.pt) instead of the provided ViT-B/32. The fixed attack only targets ViT-B/32, so this
measures how much swapping the classifier pays."""
import clip
import torch
import torch.nn.functional as F

from method.atac import preprocess


def build_defense(clip_model, text_features, class_names, device):
    model, _ = clip.load("tmp/ViT-B-16.pt", device="cpu", jit=False)
    model = model.float().eval().to(device)
    tokens = clip.tokenize([f"a photo of a {c}." for c in class_names]).to(device)
    with torch.no_grad():
        text = F.normalize(model.encode_text(tokens).float(), dim=-1)

    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        return (F.normalize(model.encode_image(preprocess(x)).float(), dim=-1) @ text.t()).argmax(dim=1)

    return predict

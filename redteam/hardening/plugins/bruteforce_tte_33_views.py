"""Brute force: prediction ensemble over 33 augmented views + identity (~7x ATAC's cost)."""
import torch

from method.atac import encode, make_view

VIEWS = ("flip", "r5", "r-5", "r10", "r-10", "r15", "r-15", "r20", "r-20", "r30", "r-30",
         "nr15", "nr-15", "nr30", "nr-30", "hr5", "hr-5", "hr10", "hr-10", "hr15", "hr-15",
         "hr20", "hr-20", "hr30", "hr-30", "hn15", "hn-15", "hn30", "hn-30",
         "flip_r15", "flip_r-15", "flip_hr15", "flip_hr-15")


def build_defense(clip_model, text_features, class_names, device):
    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        probs = 0
        for v in ("id",) + VIEWS:
            probs = probs + torch.softmax(100.0 * encode(clip_model, make_view(x, v)) @ text_features.t(), dim=-1)
        return probs.argmax(dim=1)

    return predict

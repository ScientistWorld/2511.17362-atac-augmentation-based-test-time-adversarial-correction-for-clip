"""Evaluator-owned baselines for the train slice (same interface as a method plugin).

torch is imported inside the builders: eval/train/worker.py imports this module
before it sandboxes itself, and nothing that starts threads may load before that.
"""

from eval.train.common import encode_image


def build_clip_no_defense(clip_model, text_features, class_names, device):
    """Undefended zero-shot CLIP ViT-B/32 with the fixed prompt template."""
    import torch

    @torch.no_grad()
    def predict(images):
        x = images.to(device).float().div(255.0)
        return (encode_image(clip_model, x) @ text_features.t()).argmax(dim=1)

    return predict


BASELINES = {"clip": build_clip_no_defense}

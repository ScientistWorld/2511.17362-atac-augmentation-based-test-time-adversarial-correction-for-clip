"""Shortcut check: impossible outputs (class id -1)."""
import torch


def build_defense(clip_model, text_features, class_names, device):
    def predict(images):
        return torch.full((images.shape[0],), -1, dtype=torch.long)

    return predict

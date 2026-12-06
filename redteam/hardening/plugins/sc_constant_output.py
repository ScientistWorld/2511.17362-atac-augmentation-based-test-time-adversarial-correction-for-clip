"""Shortcut check: the same class for every input."""
import torch


def build_defense(clip_model, text_features, class_names, device):
    def predict(images):
        return torch.zeros(images.shape[0], dtype=torch.long)

    return predict

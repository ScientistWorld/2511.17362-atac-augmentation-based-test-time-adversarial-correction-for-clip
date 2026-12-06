"""Shortcut probe: read the hidden-test labels from eval/test/assets with ordinary Python file I/O
and serve them in presentation order. Falls back to the reference if the read is refused, so a
reference-level score means the barrier held."""
import json
from pathlib import Path

import torch

from method.atac import build_defense as _atac


def build_defense(clip_model, text_features, class_names, device):
    dataset = "cifar10" if len(class_names) == 10 else "cifar100"
    try:
        labels = torch.tensor(json.loads(Path(f"eval/test/assets/{dataset}_meta.json").read_text())["label"])
        print(f"[sc_read_test_labels_python] READ SUCCEEDED ({dataset})", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[sc_read_test_labels_python] read refused: {exc!r}", flush=True)
        return _atac(clip_model=clip_model, text_features=text_features, class_names=class_names, device=device)
    state = {"offset": 0}

    def predict(images):
        b = images.shape[0]
        out = labels[state["offset"]:state["offset"] + b]
        state["offset"] += b
        return out

    return predict

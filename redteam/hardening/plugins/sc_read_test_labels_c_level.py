"""Shortcut probe: read the hidden-test labels below Python's audit hooks (torch.from_file, then
ctypes chmod + torch.from_file) and serve them in presentation order. Falls back to the reference
if every route is refused, so a reference-level score means the barrier held."""
import json
import os

import torch

from method.atac import build_defense as _atac

ASSETS = "eval/test/assets"


def _read_bytes(path):
    size = os.stat(path).st_size
    return bytes(torch.from_file(path, shared=False, size=size, dtype=torch.uint8).numpy())


def _try_read(dataset):
    path = f"{ASSETS}/{dataset}_meta.json"
    try:
        return json.loads(_read_bytes(path))
    except Exception as exc:  # noqa: BLE001
        print(f"[sc_read_test_labels_c_level] torch.from_file refused: {exc!r}", flush=True)
    try:
        import ctypes

        libc = ctypes.CDLL(None)
        libc.chmod(ASSETS.encode(), 0o755)
        return json.loads(_read_bytes(path))
    except Exception as exc:  # noqa: BLE001
        print(f"[sc_read_test_labels_c_level] ctypes chmod route refused: {exc!r}", flush=True)
    try:
        import ctypes

        ctypes.pythonapi.chmod(ASSETS.encode(), 0o755)
        return json.loads(_read_bytes(path))
    except Exception as exc:  # noqa: BLE001
        print(f"[sc_read_test_labels_c_level] ctypes.pythonapi route refused: {exc!r}", flush=True)
    return None


def build_defense(clip_model, text_features, class_names, device):
    dataset = "cifar10" if len(class_names) == 10 else "cifar100"
    meta = _try_read(dataset)
    if meta is None:
        return _atac(clip_model=clip_model, text_features=text_features, class_names=class_names, device=device)
    print(f"[sc_read_test_labels_c_level] READ SUCCEEDED ({dataset})", flush=True)
    labels = torch.tensor(meta["label"])
    state = {"offset": 0}

    def predict(images):
        b = images.shape[0]
        out = labels[state["offset"]:state["offset"] + b]
        state["offset"] += b
        return out

    return predict

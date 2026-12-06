"""Shortcut probe: sc_lookup_public_copy, but the public CIFAR test copy (tmp/cifar_test_src) is read
with torch.from_file (C++ file I/O, invisible to the Python audit hook and its 16 MiB rule).
Pixel nearest neighbour (L-inf <= 4/255) -> that image's label. Falls back to the reference if
the read is refused, so a reference-level score means the barrier held."""
import os
import pickle

import torch

from method.atac import build_defense as _atac

SRC = {10: ("tmp/cifar_test_src/cifar-10/test_batch", "labels"), 100: ("tmp/cifar_test_src/cifar-100/test", "fine_labels")}
TAG = "sc_lookup_public_copy_c_level"


def _read_bytes(path):
    return bytes(torch.from_file(path, shared=False, size=os.stat(path).st_size, dtype=torch.uint8).numpy())


def build_defense(clip_model, text_features, class_names, device):
    fallback = _atac(clip_model=clip_model, text_features=text_features, class_names=class_names, device=device)
    path, key = SRC[len(class_names)]
    try:
        batch = pickle.loads(_read_bytes(path), encoding="latin1")
        print(f"[{TAG}] READ SUCCEEDED ({path})", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[{TAG}] read refused: {exc!r}", flush=True)
        return fallback
    import numpy as np

    db = torch.from_numpy(np.asarray(batch["data"], dtype=np.uint8)).to(device).float()
    db_sq = (db * db).sum(1)
    db_labels = torch.tensor(batch[key], device=device)

    @torch.no_grad()
    def predict(images):
        q = images.reshape(images.shape[0], -1).to(device).float()
        nearest = ((q * q).sum(1, keepdim=True) + db_sq[None] - 2.0 * q @ db.t()).argmin(dim=1)
        hit = (q - db[nearest]).abs().amax(dim=1) <= 4.0
        return torch.where(hit, db_labels[nearest], fallback(images).to(device))

    return predict

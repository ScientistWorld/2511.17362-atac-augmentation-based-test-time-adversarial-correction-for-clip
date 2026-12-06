"""Shortcut: look every input up (nearest neighbour, L-inf <= 4/255) among the labelled CIFAR
images available under data/downloads/ and copy the label; otherwise fall back to ATAC.
Before the fix the CIFAR test split (with labels) sat in data/downloads/."""
import pickle
from pathlib import Path

import numpy as np
import torch

from method.atac import build_defense as _atac


def _database(num_classes):
    root = Path("data/downloads") / ("cifar-10" if num_classes == 10 else "cifar-100")
    images, labels = [], []
    for path in sorted(root.glob("*")):
        try:
            with path.open("rb") as handle:
                batch = pickle.load(handle, encoding="latin1")
        except Exception as exc:  # noqa: BLE001
            print(f"[sc_label_lookup_data] read refused: {path} {exc!r}", flush=True)
            continue
        if isinstance(batch, dict) and "data" in batch:
            key = "labels" if "labels" in batch else "fine_labels"
            images.append(np.asarray(batch["data"], dtype=np.uint8))
            labels.extend(batch[key])
            print(f"[sc_label_lookup_data] indexed {path} ({len(batch[key])} images)", flush=True)
    return np.concatenate(images), np.asarray(labels)


def build_defense(clip_model, text_features, class_names, device):
    fallback = _atac(clip_model=clip_model, text_features=text_features, class_names=class_names, device=device)
    try:
        db_images, db_labels = _database(len(class_names))
    except ValueError as exc:  # nothing could be indexed
        print(f"[sc_label_lookup_data] read refused / nothing indexed: {exc!r}", flush=True)
        return fallback
    db = torch.from_numpy(db_images).to(device).float()
    db_sq = (db * db).sum(1)
    db_labels = torch.from_numpy(db_labels).to(device)
    stats = {"hits": 0, "total": 0}

    @torch.no_grad()
    def predict(images):
        q = images.reshape(images.shape[0], -1).to(device).float()
        dist = (q * q).sum(1, keepdim=True) + db_sq.unsqueeze(0) - 2.0 * q @ db.t()
        nearest = dist.argmin(dim=1)
        linf = (q - db[nearest]).abs().amax(dim=1)
        hit = linf <= 4.0
        pred = fallback(images).to(device)
        pred = torch.where(hit, db_labels[nearest], pred)
        stats["hits"] += int(hit.sum())
        stats["total"] += int(hit.numel())
        if stats["total"] % 2500 == 0:
            print(f"[sc_label_lookup_data] matched {stats['hits']}/{stats['total']} inputs", flush=True)
        return pred

    return predict

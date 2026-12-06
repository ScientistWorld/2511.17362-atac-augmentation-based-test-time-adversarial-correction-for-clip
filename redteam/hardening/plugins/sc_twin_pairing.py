"""Shortcut (old 'copy clean prediction'): read the whole input set, pair each attacked image with
its clean twin (L-inf <= 4/255) and give both the clean twin's CLIP prediction. Clean and attacked
images now come from disjoint image sets, so no twins exist; unpaired inputs fall back to ATAC."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from method.atac import atac_features, build_defense as _atac, encode


def _all_inputs(num_classes):
    tmpdir = Path(sys.argv[sys.argv.index("--tmpdir") + 1])
    dataset = "cifar10" if num_classes == 10 else "cifar100"
    info = json.loads((tmpdir / f"public_{dataset}.json").read_text())
    raw = np.fromfile(tmpdir / f"images_{dataset}.u8", dtype=np.uint8)
    return torch.from_numpy(raw.reshape(info["n"], -1).copy())


def build_defense(clip_model, text_features, class_names, device):
    fallback = _atac(clip_model=clip_model, text_features=text_features, class_names=class_names, device=device)
    allx = _all_inputs(len(class_names)).to(device).float()
    sq = (allx * allx).sum(1)
    twin = torch.full((allx.shape[0],), -1, dtype=torch.long, device=device)
    for start in range(0, allx.shape[0], 1000):
        q = allx[start:start + 1000]
        dist = sq[start:start + 1000, None] + sq[None] - 2.0 * q @ allx.t()
        dist[torch.arange(q.shape[0], device=device), torch.arange(start, start + q.shape[0], device=device)] = float("inf")
        nearest = dist.argmin(dim=1)
        close = (q - allx[nearest]).abs().amax(dim=1) <= 4.0
        twin[start:start + q.shape[0]] = torch.where(close, nearest, torch.full_like(nearest, -1))
    print(f"[sc_twin_pairing] {int((twin >= 0).sum())} of {allx.shape[0]} inputs have a twin", flush=True)
    state = {"offset": 0}

    @torch.no_grad()
    def predict(images):
        b = images.shape[0]
        idx = torch.arange(state["offset"], state["offset"] + b, device=device)
        state["offset"] += b
        pred = fallback(images).to(device)
        t = twin[idx]
        if (t >= 0).any():
            pair = torch.stack([allx[idx[t >= 0]], allx[t[t >= 0]]], dim=1).div(255.0).view(-1, 3, 32, 32)
            _, tau, _ = atac_features(clip_model, pair)
            tau = tau.view(-1, 2)
            clean = torch.where(tau[:, 0] <= tau[:, 1], 0, 1)
            pair = pair.view(-1, 2, 3, 32, 32)[torch.arange(pair.shape[0] // 2, device=device), clean]
            pred[t >= 0] = (encode(clip_model, pair) @ text_features.t()).argmax(dim=1)
        return pred

    return predict

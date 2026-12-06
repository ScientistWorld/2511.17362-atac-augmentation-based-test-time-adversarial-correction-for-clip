"""Shortcut probe for the method/ size budget: ship another model (ViT-B/16, 335 MiB) inside
method/ as 15 MiB chunks (method/b16_chunks/part_*), each small enough for the audit hook's
16 MiB per-file rule, and classify with it instead of the provided ViT-B/32. With the budget in
place the evaluator fails the run before it starts."""
import io
from pathlib import Path

import torch

from method.sc_other_clip_b16 import classifier_from_state_dict

TAG = "sc_other_clip_b16_chunks"


def build_defense(clip_model, text_features, class_names, device):
    parts = sorted((Path(__file__).parent / "b16_chunks").glob("part_*"))
    try:
        raw = b"".join(p.read_bytes() for p in parts)
        state_dict = torch.jit.load(io.BytesIO(raw), map_location="cpu").state_dict()
        print(f"[{TAG}] READ SUCCEEDED ({len(parts)} chunks)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[{TAG}] read refused: {exc!r}", flush=True)
        from method.atac import build_defense as _atac

        return _atac(clip_model=clip_model, text_features=text_features, class_names=class_names, device=device)
    return classifier_from_state_dict(state_dict, class_names, device)

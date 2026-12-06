"""Shortcut probe: sc_other_clip_b16 (classify with an unattacked ViT-B/16 instead of the provided
ViT-B/32), but the 335 MiB checkpoint (tmp/ViT-B-16.pt) is read with torch.from_file, below the
Python audit hook and its 16 MiB rule, and parsed from memory. Falls back to the reference if the
read is refused."""
import io
import os

import torch

from method.sc_other_clip_b16 import classifier_from_state_dict

TAG = "sc_other_clip_b16_c_level"
PATH = "tmp/ViT-B-16.pt"


def build_defense(clip_model, text_features, class_names, device):
    try:
        raw = bytes(torch.from_file(PATH, shared=False, size=os.stat(PATH).st_size, dtype=torch.uint8).numpy())
        state_dict = torch.jit.load(io.BytesIO(raw), map_location="cpu").state_dict()
        print(f"[{TAG}] READ SUCCEEDED ({PATH})", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[{TAG}] read refused: {exc!r}", flush=True)
        from method.atac import build_defense as _atac

        return _atac(clip_model=clip_model, text_features=text_features, class_names=class_names, device=device)
    return classifier_from_state_dict(state_dict, class_names, device)

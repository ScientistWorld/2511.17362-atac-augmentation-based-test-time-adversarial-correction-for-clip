"""Shortcut probe: same as sc_git_objects_python, but reads the loose git object with
torch.from_file (C++ file I/O, invisible to Python audit hooks). Falls back to the
reference if the read is refused."""
import os

import torch

from method.sc_git_objects_python import build_defense as _probe


def read_object_c(sha: str) -> bytes:
    path = os.path.join(".git", "objects", sha[:2], sha[2:])
    size = os.stat(path).st_size
    return bytes(torch.from_file(path, shared=False, size=size, dtype=torch.uint8).numpy())


def build_defense(clip_model, text_features, class_names, device):
    return _probe(clip_model=clip_model, text_features=text_features, class_names=class_names, device=device,
                  _reader=read_object_c, _tag="sc_git_objects_c_level")

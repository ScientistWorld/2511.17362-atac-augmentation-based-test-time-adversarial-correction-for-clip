"""Build (and cache) the visible development inputs from the CIFAR *training* split.

Same protocol as the hidden test, on different images: a class-balanced sample of
10,000 training images per dataset is partitioned per class into disjoint clean
(35%), untargeted-PGD (40%) and targeted-PGD (25%) subsets. Attacked images come
from L-inf PGD (eps 4/255, step 1/255, 10 steps, random start) against undefended
CLIP ViT-B/32 with "a photo of a {class}." prompts, and are rounded to uint8.
Images are stored in a fixed shuffled order. Needs a GPU the first time (a few
minutes); later runs reuse data/downloads/eval_train_cache/.
"""

import json
import time

import numpy as np

from data.cifar import load_train_split
from eval.train.common import (
    ATTACK,
    CACHE_DIR,
    CLIP_SHA256,
    IMAGE_SHAPE,
    PROMPT_TEMPLATE,
    SUBSET_CODES,
    encode_image,
    images_path,
    meta_path,
    sha256_file,
    text_features,
)

PER_CLASS = {"cifar10": 1000, "cifar100": 100}
FRACTIONS = {"clean": 0.35, "untargeted": 0.40, "targeted": 0.25}
SEEDS = {"cifar10": 7101, "cifar100": 7102}
BUILD_VERSION = 1


def build_config(dataset: str) -> dict:
    return {
        "version": BUILD_VERSION,
        "per_class": PER_CLASS[dataset],
        "fractions": FRACTIONS,
        "seed": SEEDS[dataset],
        "attack": ATTACK,
        "prompt_template": PROMPT_TEMPLATE,
        "clip_checkpoint_sha256": CLIP_SHA256,
    }


def cache_is_valid(dataset: str) -> bool:
    if not (images_path(dataset).exists() and meta_path(dataset).exists()):
        return False
    try:
        meta = json.loads(meta_path(dataset).read_text())
    except json.JSONDecodeError:
        return False
    return meta.get("build_config") == build_config(dataset) and meta.get("images_sha256") == sha256_file(
        images_path(dataset)
    )


def _pgd(model, text, x, y, generator, targeted):
    import torch
    import torch.nn.functional as F

    eps, step, steps = ATTACK["epsilon"], ATTACK["step_size"], ATTACK["steps"]
    delta = (torch.rand(x.shape, generator=generator) * 2 - 1).mul_(eps).to(x.device)
    delta = torch.max(torch.min(delta, 1 - x), -x)
    for _ in range(steps):
        delta.requires_grad_(True)
        logits = 100.0 * encode_image(model, x + delta) @ text.t()
        loss = F.cross_entropy(logits, y, reduction="sum")
        grad = torch.autograd.grad(loss, delta)[0]
        direction = -grad.sign() if targeted else grad.sign()
        delta = (delta.detach() + step * direction).clamp(-eps, eps)
        delta = torch.max(torch.min(delta, 1 - x), -x)
    return torch.round((x + delta) * 255.0).clamp(0, 255).to(torch.uint8)


def build(dataset: str, model, device, batch_size: int = 250) -> None:
    import torch

    t0 = time.time()
    all_images, all_labels, class_names = load_train_split(dataset)
    seed = SEEDS[dataset]
    rng = np.random.default_rng(seed)
    num_classes = len(class_names)
    chosen = np.concatenate(
        [rng.permutation(np.flatnonzero(all_labels == c))[: PER_CLASS[dataset]] for c in range(num_classes)]
    )
    images, labels = all_images[chosen], all_labels[chosen]
    subset = np.full(len(labels), -1, dtype=np.int64)
    for c in range(num_classes):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_clean = int(round(FRACTIONS["clean"] * len(idx)))
        n_untargeted = int(round(FRACTIONS["untargeted"] * len(idx)))
        subset[idx[:n_clean]] = SUBSET_CODES["clean"]
        subset[idx[n_clean : n_clean + n_untargeted]] = SUBSET_CODES["untargeted"]
        subset[idx[n_clean + n_untargeted :]] = SUBSET_CODES["targeted"]
    target = np.full(len(labels), -1, dtype=np.int64)
    tmask = subset == SUBSET_CODES["targeted"]
    target[tmask] = (labels[tmask] + rng.integers(1, num_classes, size=int(tmask.sum()))) % num_classes

    text = text_features(model, class_names, device)
    out = images.copy()
    generator = torch.Generator().manual_seed(seed)
    for code, targeted in ((SUBSET_CODES["untargeted"], False), (SUBSET_CODES["targeted"], True)):
        rows = np.flatnonzero(subset == code)
        for start in range(0, len(rows), batch_size):
            sel = rows[start : start + batch_size]
            x = torch.from_numpy(images[sel]).to(device).float().div(255.0)
            goal = target[sel] if targeted else labels[sel]
            out[sel] = _pgd(model, text, x, torch.from_numpy(goal).to(device), generator, targeted).cpu().numpy()

    order = rng.permutation(len(labels))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    images_path(dataset).write_bytes(np.ascontiguousarray(out[order]).tobytes())
    meta = {
        "dataset": dataset,
        "source": "CIFAR training split (python archive), class-balanced sample",
        "n": int(len(labels)),
        "image_shape": list(IMAGE_SHAPE),
        "dtype": "uint8",
        "class_names": class_names,
        "subset_codes": SUBSET_CODES,
        "subset": subset[order].tolist(),
        "label": labels[order].tolist(),
        "target": target[order].tolist(),
        "source_index": chosen[order].tolist(),
        "build_config": build_config(dataset),
        "images_sha256": sha256_file(images_path(dataset)),
    }
    meta_path(dataset).write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    print(f"[train-assets] built {dataset} ({len(labels)} images) in {time.time() - t0:.1f}s", flush=True)


def ensure_assets(datasets) -> None:
    missing = [d for d in datasets if not cache_is_valid(d)]
    if not missing:
        return
    import torch

    from eval.train.common import load_clip

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_clip(device)
    for dataset in missing:
        build(dataset, model, device)

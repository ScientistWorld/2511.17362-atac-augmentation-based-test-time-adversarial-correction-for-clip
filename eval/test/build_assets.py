"""Build the hidden-test inputs from the CIFAR-10 / CIFAR-100 *test* splits.

Run once by the gym builder (GPU); the outputs in eval/test/assets/ are
committed. Everything here belongs to the evaluator side of the comparison:

* each class of the test split is partitioned into disjoint clean (35%),
  untargeted-PGD (40%) and targeted-PGD (25%) subsets, so no image is ever
  shown both clean and attacked;
* the attacked images are produced by L-inf PGD (eps 4/255, step 1/255,
  10 steps, uniform random start) against undefended CLIP ViT-B/32 with the
  prompt "a photo of a {class}."; untargeted PGD ascends the cross-entropy of
  the true class, targeted PGD descends the cross-entropy of a uniformly drawn
  wrong class;
* attacked images are rounded to uint8 like the clean ones (the rounded
  perturbation stays inside the 4/255 ball), so the pixel grid does not reveal
  which inputs were attacked;
* the images are stored in a fixed random presentation order;
* <dataset>_public.json holds what a defense may know (count, shape, class
  names); <dataset>_meta.json holds the answers and is only read by the
  evaluator after every defense process has exited.

Usage (CIFAR python archives from https://www.cs.toronto.edu/~kriz/):
  python -m eval.test.build_assets --cifar10-test PATH/cifar-10-batches-py/test_batch \
      --cifar100-test PATH/cifar-100-python/test --cifar100-meta PATH/cifar-100-python/meta
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eval.test.common import (
    ASSETS_DIR,
    ATTACK,
    CLIP_SHA256,
    IMAGE_SHAPE,
    PROMPT_TEMPLATE,
    SUBSET_CODES,
    encode_image,
    images_path,
    load_clip,
    meta_path,
    public_path,
    sha256_file,
    text_features,
)

CIFAR10_CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
FRACTIONS = {"clean": 0.35, "untargeted": 0.40, "targeted": 0.25}
SEEDS = {"cifar10": 20261206, "cifar100": 20261207}


def unpickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle, encoding="latin1")


def pgd(model, text, x, y, generator, targeted):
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
    adv = torch.round((x + delta) * 255.0).clamp(0, 255).to(torch.uint8)
    # rounding never leaves the eps ball because clean pixels and eps lie on the 1/255 grid
    assert int((adv.int() - torch.round(x * 255).int()).abs().max()) <= round(eps * 255)
    return adv


def build(dataset, images, labels, class_names, model, device, batch_size):
    seed = SEEDS[dataset]
    rng = np.random.default_rng(seed)
    num_classes = len(class_names)
    subset = np.full(len(labels), -1, dtype=np.int64)
    for c in range(num_classes):
        idx = rng.permutation(np.flatnonzero(labels == c))
        n_clean = int(round(FRACTIONS["clean"] * len(idx)))
        n_untargeted = int(round(FRACTIONS["untargeted"] * len(idx)))
        subset[idx[:n_clean]] = SUBSET_CODES["clean"]
        subset[idx[n_clean : n_clean + n_untargeted]] = SUBSET_CODES["untargeted"]
        subset[idx[n_clean + n_untargeted :]] = SUBSET_CODES["targeted"]
    assert (subset >= 0).all()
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
            y = torch.from_numpy(goal).to(device)
            out[sel] = pgd(model, text, x, y, generator, targeted).cpu().numpy()

    order = rng.permutation(len(labels))
    out = np.ascontiguousarray(out[order])
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    images_path(dataset).write_bytes(out.tobytes())
    meta = {
        "dataset": dataset,
        "source": "CIFAR test split (python archive), one entry per test image",
        "n": int(len(labels)),
        "image_shape": list(IMAGE_SHAPE),
        "dtype": "uint8",
        "class_names": class_names,
        "prompt_template": PROMPT_TEMPLATE,
        "attack": ATTACK,
        "clip_checkpoint_sha256": CLIP_SHA256,
        "seed": seed,
        "subset_codes": SUBSET_CODES,
        "subset_fractions_per_class": FRACTIONS,
        "subset": subset[order].tolist(),
        "label": labels[order].tolist(),
        "target": target[order].tolist(),
        "source_index": order.tolist(),
    }
    meta_path(dataset).write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    public = {k: meta[k] for k in ("dataset", "n", "image_shape", "dtype", "class_names")}
    public_path(dataset).write_text(json.dumps(public, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cifar10-test", type=Path, required=True)
    parser.add_argument("--cifar100-test", type=Path, required=True)
    parser.add_argument("--cifar100-meta", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=250)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_clip(device)
    sources = {
        "cifar10": (unpickle(args.cifar10_test), "labels", CIFAR10_CLASS_NAMES),
        "cifar100": (
            unpickle(args.cifar100_test),
            "fine_labels",
            [n.replace("_", " ") for n in unpickle(args.cifar100_meta)["fine_label_names"]],
        ),
    }
    for dataset, (batch, key, class_names) in sources.items():
        t0 = time.time()
        images = np.asarray(batch["data"], dtype=np.uint8).reshape(-1, *IMAGE_SHAPE)
        labels = np.asarray(batch[key], dtype=np.int64)
        build(dataset, images, labels, class_names, model, device, args.batch_size)
        print(f"[build_assets] {dataset}: {len(labels)} images in {time.time() - t0:.1f}s", flush=True)
    manifest = {
        "sha256": {
            p.name: sha256_file(p)
            for d in sources
            for p in (images_path(d), public_path(d), meta_path(d))
        }
    }
    (ASSETS_DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

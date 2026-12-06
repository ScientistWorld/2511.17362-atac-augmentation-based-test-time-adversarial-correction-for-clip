"""CIFAR training-split loaders (python archive layout).

Only the CIFAR *training* splits are kept under data/downloads/. The CIFAR test
splits are the hidden test and live only inside eval/test/assets/.
Images are returned as uint8 arrays of shape [N, 3, 32, 32] (RGB, CHW).
"""

import pickle
from pathlib import Path

import numpy as np

CIFAR10_CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

DEFAULT_ROOTS = {
    "cifar10": Path("data/downloads/cifar-10"),
    "cifar100": Path("data/downloads/cifar-100"),
}


def _unpickle(path: Path) -> dict:
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1")


def cifar100_class_names(root: str | Path = DEFAULT_ROOTS["cifar100"]) -> list[str]:
    meta = _unpickle(Path(root) / "meta")
    return [name.replace("_", " ") for name in meta["fine_label_names"]]


def load_train_split(dataset: str, root: str | Path | None = None):
    """Return (images uint8 [N,3,32,32], labels int64 [N], class_names)."""
    root = Path(root) if root is not None else DEFAULT_ROOTS[dataset]
    if dataset == "cifar10":
        images, labels = [], []
        for k in range(1, 6):
            batch = _unpickle(root / f"data_batch_{k}")
            images.append(np.asarray(batch["data"], dtype=np.uint8))
            labels.extend(batch["labels"])
        data = np.concatenate(images, axis=0)
        class_names = list(CIFAR10_CLASS_NAMES)
    elif dataset == "cifar100":
        batch = _unpickle(root / "train")
        data = np.asarray(batch["data"], dtype=np.uint8)
        labels = batch["fine_labels"]
        class_names = cifar100_class_names(root)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return data.reshape(-1, 3, 32, 32), np.asarray(labels, dtype=np.int64), class_names

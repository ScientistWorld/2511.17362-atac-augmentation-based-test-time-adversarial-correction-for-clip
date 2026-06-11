import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


CLASS_NAMES = [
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


class CIFAR10Test(Dataset):
    """Minimal CIFAR-10 test loader for the original python archive layout."""

    def __init__(self, root: str | Path, limit: int | None = None):
        root = Path(root)
        batch_path = root / "test_batch"
        if not batch_path.exists():
            raise FileNotFoundError(f"Missing CIFAR-10 test batch at {batch_path}")
        with batch_path.open("rb") as handle:
            batch = pickle.load(handle, encoding="latin1")
        images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = np.asarray(batch["labels"], dtype=np.int64)
        if limit is not None:
            images = images[:limit]
            labels = labels[:limit]
        self.images = images
        self.labels = labels

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])
        return image, int(self.labels[index]), int(index)

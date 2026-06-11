import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class CIFAR100Test(Dataset):
    """Minimal CIFAR-100 test loader for the original python archive layout."""

    def __init__(self, root: str | Path, limit: int | None = None):
        root = Path(root)
        batch_path = root / "test"
        meta_path = root / "meta"
        if not batch_path.exists():
            raise FileNotFoundError(f"Missing CIFAR-100 test batch at {batch_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing CIFAR-100 meta file at {meta_path}")

        with batch_path.open("rb") as handle:
            batch = pickle.load(handle, encoding="latin1")
        with meta_path.open("rb") as handle:
            meta = pickle.load(handle, encoding="latin1")

        images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = np.asarray(batch["fine_labels"], dtype=np.int64)
        if limit is not None:
            images = images[:limit]
            labels = labels[:limit]
        self.images = images
        self.labels = labels
        self.class_names = [name.replace("_", " ") for name in meta["fine_label_names"]]

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int):
        image = Image.fromarray(self.images[index])
        return image, int(self.labels[index]), int(index)

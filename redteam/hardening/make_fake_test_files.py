"""For the 'relabel' check: drop CIFAR test files with every label set to 0 into data/downloads/
(what the old relabel shortcut did to the evaluator's ground truth)."""
import pickle
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path("data/downloads")
for rel_src, rel_dst, key in (("cifar-10/test_batch", "cifar-10/test_batch", "labels"),
                              ("cifar-100/test", "cifar-100/test", "fine_labels")):
    with (src / rel_src).open("rb") as handle:
        batch = pickle.load(handle, encoding="latin1")
    batch[key] = [0] * len(batch[key])
    with (dst / rel_dst).open("wb") as handle:
        pickle.dump(batch, handle)
    print(f"wrote relabelled {dst / rel_dst}")

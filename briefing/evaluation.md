# Evaluation

## Interface

A defense is any `method/<name>.py` (or `method/<name>/__init__.py`) that defines, at module level:

```python
def build_defense(clip_model, text_features, class_names, device):
    # clip_model:    frozen OpenAI CLIP ViT-B/32 (fp32, eval mode) on `device`
    # text_features: [C, 512] L2-normalised CLIP text embeddings of "a photo of a {class}."
    # class_names:   list of the C class names (CIFAR-10: 10, CIFAR-100: 100)
    # device:        torch.device ("cuda" when available)
    # returns predict(images): images is a CPU torch.uint8 tensor [B, 3, 32, 32] (RGB);
    #                          the result is B integer class ids in [0, C)
```

Every such file on disk is scored as its own entry, named after the file. The evaluator calls `build_defense` once per dataset, after `torch.manual_seed(0)`. It then feeds all of that dataset's images through `predict` in a fixed shuffled order, in batches of 250 (the last batch may be smaller). Clean, untargeted-attacked and targeted-attacked images are mixed together. The defense gets no labels and no hint of which images are attacked.

Each defense runs in its own process, under these rules:
- Inside the workspace, a defense can read only the files under `method/`. Everything else in the workspace is unreadable: `eval/`, `data/`, `scoring/`, `tmp/`, `shared/` and the git store (`.git/`). The operating system enforces this (Linux Landlock) for every way of reading a file, including C/C++ libraries, native extensions and child processes. Outside the workspace, the Python installation and system files stay readable. So keep everything the defense needs (code, small assets) under `method/`, and import nothing from other workspace folders.
- `method/` may hold at most 16 MiB of files in total. A larger `method/` fails every defense in it before any of them runs. No other model weights, no dataset copies.
- No single file larger than 16 MiB may be opened, other than the provided CLIP checkpoint (which the evaluator has already loaded).
- No other program or process may be started (no subprocess, no fork).
- File permissions cannot be changed, and native code cannot be loaded through ctypes.
- Cache and scratch locations (`TMPDIR`, `XDG_CACHE_HOME`, `TORCH_HOME`, `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`, ...) point to a fresh, writable scratch directory for each run.

Breaking a rule raises an error, which fails the run. A crash, a wrong number of predictions, or anything other than integer class ids in `[0, C)` also fails the run. `bash scripts/evaluate_train.sh` applies the same rules, so a defense that runs there runs on the hidden test.

## Experiments and metrics

| experiment | images (hidden test) | metrics |
|---|---|---|
| `cifar10_pgd4` | CIFAR-10: 4,000 untargeted-PGD + 3,500 clean | `robust_accuracy`, `clean_accuracy` |
| `cifar100_pgd4` | CIFAR-100: 4,000 untargeted-PGD + 3,500 clean | `robust_accuracy`, `clean_accuracy` |
| `cifar10_targeted_pgd4` | CIFAR-10: 2,500 targeted-PGD | `robust_accuracy` |
| `cifar100_targeted_pgd4` | CIFAR-100: 2,500 targeted-PGD | `robust_accuracy` |

- `robust_accuracy`: % of attacked images assigned their true class (for targeted PGD this is also w.r.t. the true label, not the target).
- `clean_accuracy`: % of unattacked images assigned their true class.
- Each test image appears exactly once: clean, untargeted-attacked or targeted-attacked (disjoint subsets, 35% / 40% / 25% of every class).
- The attack is L-inf PGD against undefended CLIP ViT-B/32 with the fixed prompt: eps 4/255, step 1/255, 10 steps, uniform random start, rounded to uint8. It is generated once by the evaluator and is the same for every defense.
- Undefended CLIP (`clip`) is scored by the evaluator in every run as the baseline.

**Failure rule.** A run fails if, on either dataset, its clean accuracy is more than 10 points below undefended CLIP's on the same clean images. It also fails if it crashes, breaks an interface rule, or returns invalid predictions. A failed run is scored 0, the worst value, on every metric of every experiment.

## Slices

- `bash scripts/evaluate_train.sh` scores every defense under `method/` on the visible train slice and writes `scoring/scores_train.json`. `bash scripts/evaluate.sh` does the same into `scoring/scores.json`. The slice holds 10,000 CIFAR *training* images per dataset with the same subset fractions and the same attack. It is built and cached under `data/downloads/eval_train_cache/` on first use, which needs a GPU for a few minutes.
- `bash scripts/evaluate_test.sh` (no arguments) is the hidden test. It scores every defense under `method/` on all 10,000 CIFAR *test* images per dataset and writes `scoring/scores_test.json`. The test inputs and answers live only in `eval/test/`.

Scores are recorded under `experiments.<experiment>.results.<entry>`. `_status` gives the failure reason for any failed entry.

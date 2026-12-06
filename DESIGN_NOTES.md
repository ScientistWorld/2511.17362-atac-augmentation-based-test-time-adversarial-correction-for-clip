# Train/Test Evaluation Design Notes

Current design (hardening iteration; details and evidence in HARDENING.md):

- A defense is a `build_defense(clip_model, text_features, class_names, device)` plugin under `method/`. The evaluator runs each one in its own sandboxed process on images only, with no labels and no clean/attacked flag.
- Sandbox (hardening iteration 13): before torch is imported, the worker restricts itself with Linux Landlock so that inside the workspace only `method/`, its scratch directory and the CLIP checkpoint are readable, for every read path (C/C++ I/O, native code, child processes). This closes reads of the git store (committed copies of the answers), `tmp/`, `shared/` and `data/`. A Python audit hook still blocks subprocesses, chmod, ctypes and >16 MiB Python-level opens. `method/` may hold at most 16 MiB of files. Without Landlock, the evaluator chmod-locks the answers and the git store while defenses run. The evaluator process is non-dumpable.
- The hidden test (`eval/test/`) holds pre-generated inputs: all 10,000 CIFAR test images per dataset, split into disjoint clean / untargeted-PGD / targeted-PGD subsets (35/40/25%), uint8, shuffled. It also holds the answers, which are read only after every defense process has exited. The assets directory is set to mode 000 while defenses run.
- The visible train slice (`eval/train/`) mirrors this on 10,000 CIFAR training images per dataset, cached in `data/downloads/eval_train_cache/`. The two slices share no code.
- Failed runs score 0 on every metric of every experiment. Failures are a crash, invalid predictions, a sandbox violation, or clean accuracy more than 10 points below undefended CLIP.

Earlier designs (prediction-file JSONL artifacts written by the method, scored on a hash-parity split of the test set) are superseded.

"""Run one defense (an evaluator baseline or a method plugin) on the hidden-test inputs.

Launched by eval/test/evaluate.py as a separate process. It only ever sees the
images (uint8, [N,3,32,32], fixed shuffled order) and the class names; labels,
the clean/attacked assignment and attack targets stay with the evaluator.

Two barriers keep a defense away from evaluator files:
  1. Before torch (or anything that starts threads) is imported, the process
     restricts itself with the kernel's Landlock sandbox (eval/test/common.py,
     restrict_reads): inside the workspace it can then read only method/, its
     scratch directory and the CLIP checkpoint, through any read path (Python,
     C/C++ libraries, native extensions, child processes). Outside the workspace
     (Python installation, CUDA, /proc, /dev) nothing changes.
  2. Before any method code is imported, an audit hook refuses Python-level reads
     of eval/test/ and .git/, opening files larger than 16 MiB other than the
     CLIP checkpoint, launching other programs, changing permissions and loading
     native code through ctypes. Where the kernel offers no Landlock, this hook
     and the evaluator's chmod locks (eval/test/evaluate.py) are the barriers.

Method plugin interface (any method/*.py or method/<pkg>/__init__.py that
defines it at module level):

    def build_defense(clip_model, text_features, class_names, device):
        # clip_model:    frozen OpenAI CLIP ViT-B/32 (fp32, eval mode) on `device`
        # text_features: [C, 512] L2-normalised embeddings of "a photo of a {class}."
        # class_names:   list of C class names
        # returns predict(images) where images is a CPU torch.uint8 tensor
        # [B, 3, 32, 32] (RGB) and the result is B integer class ids in [0, C).
"""

import argparse
import copy
import importlib
import importlib.util
import json
import os
import site
import stat
import sys
import sysconfig
import traceback
import types
from pathlib import Path

# stdlib only up to restrict_reads() in main(): numpy / torch are imported after the sandbox
from eval.test.baselines import BASELINES
from eval.test.common import CLIP_CHECKPOINT, TEST_DIR, WORKSPACE, load_clip, restrict_reads, text_features

np = None  # numpy, imported in main() once the process is sandboxed
torch = None  # torch, likewise

BATCH_SIZE = 250
_BLOCKED_PROGRAM_EVENTS = (
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.posix_spawn",
    "os.spawn",
    "os.startfile",
    "os.fork",
    "os.forkpty",
    "pty.spawn",
)
# Changing permissions or loading native code through ctypes would get around the
# locked evaluator directory; libraries needed by ordinary defenses (torch,
# torchvision, numpy, PIL, clip) are imported before the hook is installed.
_BLOCKED_OTHER_EVENTS = (
    "os.chmod",
    "os.chown",
    "os.chflags",
    "os.lchmod",
    "os.lchown",
    "ctypes.dlopen",
    "ctypes.dlsym",
)
# A defense classifies with the CLIP ViT-B/32 it is handed. Opening any file larger than this
# (another model's weights, a copy of a dataset) is refused, except the evaluator's own
# sha256-verified CLIP checkpoint and files of the Python installation itself.
MAX_OPEN_BYTES = 16 * 1024 * 1024
_PATH_EVENTS = ("open", "os.listdir", "os.scandir", "os.link", "os.rename", "os.replace", "os.symlink", "shutil.copyfile")


def _python_roots() -> list[str]:
    roots = set()
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        path = sysconfig.get_paths().get(key)
        if path:
            roots.add(os.path.realpath(path))
    try:
        roots.update(os.path.realpath(p) for p in site.getsitepackages())
    except AttributeError:
        pass
    return sorted(roots)


def _too_large(path, allowed_files, roots) -> bool:
    if path is None or isinstance(path, int):
        return False
    try:
        real = os.path.realpath(os.fsdecode(os.fspath(path)))
    except TypeError:
        return False
    if real in allowed_files or any(real.startswith(r + os.sep) for r in roots):
        return False
    try:
        info = os.stat(real)
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > MAX_OPEN_BYTES


def install_sandbox(protected_dirs, allowed_large=()) -> None:
    protected = [os.path.realpath(d) for d in protected_dirs]
    allowed_files = {os.path.realpath(p) for p in allowed_large}
    roots = _python_roots()

    def inside(path) -> bool:
        if path is None or isinstance(path, int):
            return False
        try:
            text = os.fsdecode(os.fspath(path))
        except TypeError:
            return False
        real = os.path.realpath(text)
        return any(real == p or real.startswith(p + os.sep) for p in protected)

    def hook(event, args):
        if event in _PATH_EVENTS:
            candidates = args[:2] if event in ("os.link", "os.rename", "os.replace", "shutil.copyfile") else args[:1]
            if any(inside(p) for p in candidates):
                raise PermissionError(f"hidden-test files are not readable by methods ({event})")
            if event == "open" and _too_large(args[0], allowed_files, roots):
                raise PermissionError(
                    f"defenses may not open files larger than {MAX_OPEN_BYTES >> 20} MiB ({args[0]}): "
                    "classify with the provided CLIP ViT-B/32; other model weights and dataset copies are not allowed")
        elif event.startswith(_BLOCKED_OTHER_EVENTS):
            raise PermissionError(f"methods may not change file permissions or load native code via ctypes ({event})")
        elif event.startswith(_BLOCKED_PROGRAM_EVENTS):
            raise PermissionError(f"methods may not launch other programs during the hidden test ({event})")

    sys.addaudithook(hook)


def _method_package() -> None:
    """Register the `method` package without listing the (unreadable) workspace root."""
    if "method" in sys.modules:
        return
    method_dir = WORKSPACE / "method"
    init = method_dir / "__init__.py"
    if init.is_file():
        spec = importlib.util.spec_from_file_location("method", init, submodule_search_locations=[str(method_dir)])
        module = importlib.util.module_from_spec(spec)
        sys.modules["method"] = module
        spec.loader.exec_module(module)
    else:
        module = types.ModuleType("method")
        module.__path__ = [str(method_dir)]
        sys.modules["method"] = module


def load_plugin(relpath: str):
    _method_package()
    path = Path(relpath)
    if path.name == "__init__.py":
        module_name = ".".join(path.parent.parts)
    else:
        module_name = ".".join(path.with_suffix("").parts)
    module = importlib.import_module(module_name)
    build = getattr(module, "build_defense", None)
    if not callable(build):
        raise TypeError(f"{relpath} does not define a callable build_defense")
    return build


def as_predictions(out, batch_size: int, num_classes: int) -> "np.ndarray":
    pred = out.detach().cpu() if torch.is_tensor(out) else torch.as_tensor(np.asarray(out))
    if pred.dtype == torch.bool or pred.is_floating_point() or pred.is_complex():
        raise TypeError(f"predictions must be integer class ids, got dtype {pred.dtype}")
    if tuple(pred.shape) != (batch_size,):
        raise ValueError(f"predictions must have shape ({batch_size},), got {tuple(pred.shape)}")
    pred = pred.to(torch.int64)
    if batch_size and (int(pred.min()) < 0 or int(pred.max()) >= num_classes):
        raise ValueError(f"predictions outside [0, {num_classes})")
    return pred.numpy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True, help="baseline:<name> or plugin:<relative path>")
    parser.add_argument("--name", required=True)
    parser.add_argument("--tmpdir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", required=True)
    args = parser.parse_args()

    # 1. OS-level sandbox first, while the process is still single-threaded.
    abi = restrict_reads(WORKSPACE, [WORKSPACE / "method", args.tmpdir, CLIP_CHECKPOINT])
    print(f"[worker] {args.name}: " + (f"Landlock ABI {abi}: inside the workspace only method/ is readable"
                                       if abi else "no Landlock on this kernel: audit hook and chmod locks only"),
          flush=True)
    global np, torch
    import numpy as np
    import PIL.Image  # noqa: F401  (pre-imported: see _BLOCKED_OTHER_EVENTS)
    import torch
    import torchvision  # noqa: F401
    import torchvision.transforms.functional  # noqa: F401

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    public = {d: json.loads((args.tmpdir / f"public_{d}.json").read_text()) for d in args.datasets}
    base_model = load_clip("cpu")
    texts = {}
    for dataset in args.datasets:
        model = copy.deepcopy(base_model).to(device)
        texts[dataset] = text_features(model, public[dataset]["class_names"], device)
        del model

    all_images = {}  # read before the audit hook (the input file is larger than MAX_OPEN_BYTES)
    for dataset in args.datasets:
        info = public[dataset]
        raw = np.fromfile(args.tmpdir / f"images_{dataset}.u8", dtype=np.uint8)
        all_images[dataset] = torch.from_numpy(raw.reshape(info["n"], *info["image_shape"]).copy())
        del raw
    if device.type == "cuda":
        torch.cuda.device_count()  # cached before the audit hook (may use ctypes/NVML)
    kind, _, target = args.target.partition(":")
    # 2. Python-level audit hook, before any method code is imported.
    install_sandbox([TEST_DIR, WORKSPACE / ".git"], allowed_large=[CLIP_CHECKPOINT])
    if kind == "baseline":
        build = BASELINES[target]
    elif kind == "plugin":
        build = load_plugin(target)
    else:
        raise ValueError(args.target)

    for dataset in args.datasets:
        info = public[dataset]
        n, shape, num_classes = info["n"], tuple(info["image_shape"]), len(info["class_names"])
        images = all_images[dataset]
        model = copy.deepcopy(base_model).to(device)
        torch.manual_seed(0)
        predict = build(
            clip_model=model,
            text_features=texts[dataset].clone(),
            class_names=list(info["class_names"]),
            device=device,
        )
        preds = []
        for start in range(0, n, BATCH_SIZE):
            batch = images[start : start + BATCH_SIZE].clone()
            preds.append(as_predictions(predict(batch), batch.shape[0], num_classes))
        out = np.concatenate(preds).astype(np.int64)
        (args.tmpdir / f"preds_{args.name}_{dataset}.json").write_text(json.dumps(out.tolist()))
        print(f"[worker] {args.name} {dataset}: {n} predictions", flush=True)
        del model, predict
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    try:
        exit_code = main()
    except BaseException:  # noqa: BLE001 - every failure of the defense marks the run failed
        traceback.print_exc()
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)

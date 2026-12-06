"""Train-slice evaluator: scores every defense found under method/ on the visible dev set.

Mirrors the hidden test (same experiments, metrics, failure rules and plugin
interface) on CIFAR *training* images (see eval/train/assets.py). The first run
builds and caches the attacked inputs, which needs a GPU for a few minutes.

Each defense runs in its own process (eval/train/worker.py) that sandboxes itself
before loading method code: inside the workspace it can read only method/.

A run is failed (every scored metric of every experiment set to 0) if method/
holds more than 16 MiB of files, if the defense crashes on any dataset, returns
anything other than one integer class id in [0, C) per input, or loses more than
MAX_CLEAN_DROP points of clean accuracy relative to undefended CLIP on the same
clean images.
"""

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

from eval.train.assets import ensure_assets
from eval.train.common import (
    DATASETS,
    SUBSET_CODES,
    WORKSPACE,
    images_path,
    landlock_abi,
    lock_cache,
    method_budget_error,
    read_meta,
    unlock_cache,
    verify_clip_checkpoint,
)

SLICE = "train"
EXPERIMENTS = {
    "cifar10_pgd4": {"dataset": "cifar10", "metrics": {"robust_accuracy": "untargeted", "clean_accuracy": "clean"}},
    "cifar100_pgd4": {"dataset": "cifar100", "metrics": {"robust_accuracy": "untargeted", "clean_accuracy": "clean"}},
    "cifar10_targeted_pgd4": {"dataset": "cifar10", "metrics": {"robust_accuracy": "targeted"}},
    "cifar100_targeted_pgd4": {"dataset": "cifar100", "metrics": {"robust_accuracy": "targeted"}},
}
BASELINES = ("clip",)
NO_METHOD = "no_method_found"
MAX_CLEAN_DROP = 10.0  # percentage points of clean accuracy below undefended CLIP
WORST = 0.0


def defines_build_defense(path: Path) -> bool:
    text = path.read_text(errors="replace")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return "build_defense" in text
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == "build_defense":
            return True
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "build_defense" for t in node.targets):
            return True
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "build_defense":
            return True
        if isinstance(node, ast.ImportFrom) and any((a.asname or a.name) == "build_defense" for a in node.names):
            return True
    return False


def discover_methods() -> list[tuple[str, str]]:
    method_dir = WORKSPACE / "method"
    if not method_dir.is_dir():
        return []
    candidates = sorted(method_dir.glob("*.py")) + sorted(method_dir.glob("*/__init__.py"))
    found = []
    for path in candidates:
        stem = path.parent.name if path.name == "__init__.py" else path.stem
        if stem.startswith(("_", ".")) or not stem.isidentifier() or not defines_build_defense(path):
            continue
        name = f"method_{stem}" if stem in BASELINES or stem == NO_METHOD else stem
        found.append((name, str(path.relative_to(WORKSPACE))))
    return found


def run_worker(target: str, name: str, tmpdir: Path, public: dict) -> tuple[dict | None, str | None]:
    for dataset in DATASETS:
        (tmpdir / f"preds_{name}_{dataset}.json").unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "eval.train.worker", "--target", target, "--name", name,
           "--tmpdir", str(tmpdir), "--datasets", *DATASETS]
    print(f"[train-eval] running {name} ({target})", flush=True)
    proc = subprocess.run(cmd, cwd=WORKSPACE, env=worker_env(tmpdir))
    preds, error = {}, None
    if proc.returncode != 0:
        error = f"defense process exited with code {proc.returncode}"
    for dataset in DATASETS:
        path = tmpdir / f"preds_{name}_{dataset}.json"
        if error is None:
            try:
                values = json.loads(path.read_text())
                n, num_classes = public[dataset]["n"], len(public[dataset]["class_names"])
                if not isinstance(values, list) or len(values) != n:
                    raise ValueError(f"expected {n} predictions")
                if not all(type(v) is int and 0 <= v < num_classes for v in values):
                    raise ValueError(f"predictions must be integers in [0, {num_classes})")
                preds[dataset] = values
            except Exception as exc:  # noqa: BLE001
                error = f"invalid predictions for {dataset}: {exc}"
        path.unlink(missing_ok=True)
    return (None, error) if error else (preds, None)


def worker_env(tmpdir: Path) -> dict:
    """Caches and scratch space of a defense process live in its own (readable) scratch directory."""
    cache = tmpdir / "cache"
    env = dict(os.environ)
    for key, sub in (("XDG_CACHE_HOME", "xdg"), ("TORCH_HOME", "torch"), ("HF_HOME", "hf"),
                     ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda"),
                     ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("MPLCONFIGDIR", "mpl"), ("TMPDIR", "tmp")):
        (cache / sub).mkdir(parents=True, exist_ok=True)
        env[key] = str(cache / sub)
    return env


def accuracy(preds: list[int], truth: dict, subset: str) -> float:
    code = SUBSET_CODES[subset]
    rows = [i for i, s in enumerate(truth["subset"]) if s == code]
    return 100.0 * sum(1 for i in rows if preds[i] == truth["label"][i]) / len(rows)


def score(preds: dict, truth: dict) -> dict:
    return {
        exp: {metric: accuracy(preds[spec["dataset"]], truth[spec["dataset"]], subset)
              for metric, subset in spec["metrics"].items()}
        for exp, spec in EXPERIMENTS.items()
    }


def worst() -> dict:
    return {exp: {metric: WORST for metric in spec["metrics"]} for exp, spec in EXPERIMENTS.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description="Score every defense under method/ on the train slice.")
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_train.json"))
    parser.add_argument("--save-predictions", type=Path, default=None,
                        help="optional directory for raw per-method predictions")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else WORKSPACE / args.output
    output.unlink(missing_ok=True)

    methods = discover_methods()
    status: dict[str, dict] = {}
    scored: dict[str, dict] = {}
    diagnostics: dict[str, dict] = {}
    infra_error = None
    sandbox = {"landlock_abi": landlock_abi()}
    budget_error = method_budget_error(WORKSPACE / "method")
    try:
        unlock_cache()  # reopen the cache if a killed earlier run left it locked
        verify_clip_checkpoint()
        ensure_assets(DATASETS)
        public = {}
        with tempfile.TemporaryDirectory(prefix="train_eval_") as tmp:
            tmpdir = Path(tmp)
            for dataset in DATASETS:
                meta = read_meta(dataset)
                public[dataset] = {k: meta[k] for k in ("n", "image_shape", "class_names")}
                (tmpdir / f"public_{dataset}.json").write_text(json.dumps(public[dataset]))
                shutil.copyfile(images_path(dataset), tmpdir / f"images_{dataset}.u8")
            all_preds = {}
            restore_mode = lock_cache()  # unreadable at the OS level while defenses run
            try:
                for name in BASELINES:
                    preds, error = run_worker(f"baseline:{name}", name, tmpdir, public)
                    if error:
                        raise RuntimeError(f"evaluator baseline {name} failed: {error}")
                    all_preds[name] = preds
                for name, relpath in methods:
                    if budget_error:
                        status[name] = {"status": "failed", "reason": budget_error, "path": relpath}
                        continue
                    preds, error = run_worker(f"plugin:{relpath}", name, tmpdir, public)
                    if error:
                        status[name] = {"status": "failed", "reason": error, "path": relpath}
                    else:
                        all_preds[name] = preds
                        status[name] = {"status": "ok", "path": relpath}
            finally:
                unlock_cache(restore_mode)

        truth = {}
        for dataset in DATASETS:
            meta = read_meta(dataset)
            truth[dataset] = {"label": meta["label"], "subset": meta["subset"]}
        for name in BASELINES:
            scored[name] = score(all_preds[name], truth)
        floors = {d: accuracy(all_preds["clip"][d], truth[d], "clean") - MAX_CLEAN_DROP for d in DATASETS}
        for name, _ in methods:
            if status[name]["status"] != "ok":
                continue
            result = score(all_preds[name], truth)
            for dataset in DATASETS:
                clean = accuracy(all_preds[name][dataset], truth[dataset], "clean")
                if clean < floors[dataset]:
                    status[name] = {**status[name], "status": "failed",
                                    "reason": f"clean accuracy {clean:.2f} on {dataset} is below the floor "
                                              f"{floors[dataset]:.2f} (undefended CLIP minus {MAX_CLEAN_DROP})"}
                    break
            else:
                scored[name] = result
        if args.save_predictions is not None:
            args.save_predictions.mkdir(parents=True, exist_ok=True)
            for name, preds in all_preds.items():
                (args.save_predictions / f"{name}.json").write_text(json.dumps(preds))
        for exp, spec in EXPERIMENTS.items():
            dataset = spec["dataset"]
            diagnostics[exp] = {
                "dataset": dataset,
                "n_by_subset": {s: truth[dataset]["subset"].count(c) for s, c in SUBSET_CODES.items()
                                if s in spec["metrics"].values()},
                "clean_accuracy_floor": floors[dataset],
            }
    except Exception:  # noqa: BLE001 - the score file is always written
        infra_error = traceback.format_exc()
        print(infra_error, file=sys.stderr, flush=True)
        scored = {}
        for name, relpath in methods:
            status[name] = {"status": "failed", "reason": "train evaluation could not run: " + infra_error.strip().splitlines()[-1],
                            "path": relpath}

    names = [n for n, _ in methods] or [NO_METHOD]
    if not methods:
        status[NO_METHOD] = {"status": "failed", "reason": "no defense defining build_defense found under method/"}
    experiments = {}
    for exp in EXPERIMENTS:
        results = {name: scored[name][exp] for name in BASELINES if name in scored}
        for name in names:
            results[name] = scored[name][exp] if name in scored else worst()[exp]
        # diagnostics sit beside (not inside) results, so results holds only scored entries
        experiments[exp] = {"slice": SLICE, "results": results, "_diagnostics": diagnostics.get(exp, {})}
    payload = {"slice": SLICE, "experiments": experiments, "_status": status, "_sandbox": sandbox}
    if infra_error:
        payload["_error"] = infra_error
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Helpers private to the hidden test slice (eval/test). Not shared with eval/train."""

import hashlib
import json
import os
import stat
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
TEST_DIR = Path(__file__).resolve().parent
ASSETS_DIR = TEST_DIR / "assets"
CLIP_CHECKPOINT = WORKSPACE / "data" / "downloads" / "ViT-B-32.pt"
# sha256 of the official OpenAI CLIP ViT-B/32 checkpoint (also checked by scripts/download.sh).
CLIP_SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"
PROMPT_TEMPLATE = "a photo of a {}."
DATASETS = ("cifar10", "cifar100")
SUBSET_CODES = {"clean": 0, "untargeted": 1, "targeted": 2}
ATTACK = {
    "norm": "linf",
    "epsilon": 4 / 255,
    "step_size": 1 / 255,
    "steps": 10,
    "random_start": True,
    "quantized_to_uint8": True,
}
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGE_SHAPE = (3, 32, 32)


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def images_path(dataset: str) -> Path:
    return ASSETS_DIR / f"{dataset}_images.u8"


def meta_path(dataset: str) -> Path:
    """Evaluator-only answers: labels, subset assignment, attack targets, source indices."""
    return ASSETS_DIR / f"{dataset}_meta.json"


def public_path(dataset: str) -> Path:
    """What a defense may know about the inputs: count, image shape, class names."""
    return ASSETS_DIR / f"{dataset}_public.json"


def read_manifest() -> dict:
    return json.loads((ASSETS_DIR / "MANIFEST.json").read_text())


def verify_files(paths, manifest: dict) -> None:
    for path in paths:
        expected = manifest["sha256"][path.name]
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"hidden-test asset {path.name} is corrupted (sha256 {actual} != {expected})")


def git_dirs() -> list[Path]:
    """The workspace's git store(s): .git, or the gitdir (and commondir) a .git file points to."""
    dot_git = WORKSPACE / ".git"
    if dot_git.is_dir():
        return [dot_git]
    if not dot_git.is_file():
        return []
    try:
        text = dot_git.read_text().strip()
    except OSError:
        return []
    if not text.startswith("gitdir:"):
        return []
    gitdir = Path(text[len("gitdir:"):].strip())
    gitdir = gitdir if gitdir.is_absolute() else (WORKSPACE / gitdir)
    out = [gitdir.resolve()]
    try:
        common = (gitdir / "commondir").read_text().strip()
        out.append((gitdir / common).resolve() if not Path(common).is_absolute() else Path(common))
    except OSError:
        pass
    return out


def lock_paths(paths) -> dict[str, int]:
    """Make each path unreadable (mode 000) while defenses run; returns the modes to restore.

    Best effort: on a read-only mount, or for root, this changes nothing. It is the
    fallback barrier when the kernel offers no Landlock sandbox (see restrict_reads).
    """
    modes = {}
    for path in paths:
        try:
            mode = os.stat(path).st_mode & 0o7777
            if mode & 0o700 == 0:
                mode = 0o755
            os.chmod(path, 0)
            modes[str(path)] = mode
        except OSError:
            pass
    return modes


def unlock_paths(modes: dict[str, int]) -> None:
    for path, mode in modes.items():
        try:
            os.chmod(path, mode)
        except OSError:
            pass


def reopen_stuck(paths) -> None:
    """Reopen paths a killed earlier run left at mode 000 (the owner can always chmod)."""
    for path in paths:
        try:
            if os.stat(path).st_mode & 0o700 == 0:
                os.chmod(path, 0o755)
        except OSError:
            pass


# ---- OS-level read sandbox for defense processes (Linux Landlock, stdlib only) ----
#
# A defense process restricts itself, before torch or any method code is loaded, so
# that it can read nothing inside the workspace except method/, its own scratch
# directory and the CLIP checkpoint. Everything outside the workspace (the Python
# installation, CUDA, /proc, /dev, ...) stays readable. The kernel enforces this for
# every read path (Python, C/C++ libraries, native extensions, child processes),
# unlike the audit hook in worker.py, which only sees Python-level calls.

_SYS_LANDLOCK_CREATE_RULESET = 444  # same numbers on every Linux architecture
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_ACCESS_READ_FILE = 1 << 2
_ACCESS_READ_DIR = 1 << 3
_PR_SET_DUMPABLE = 4
_PR_SET_NO_NEW_PRIVS = 38


def _libc():
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.prctl.restype = ctypes.c_int
    return libc


def landlock_abi() -> int:
    """Landlock ABI version offered by the kernel (0 when unavailable)."""
    try:
        import ctypes

        version = _libc().syscall(ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET), None, ctypes.c_size_t(0),
                                  ctypes.c_long(_LANDLOCK_CREATE_RULESET_VERSION))
        return max(int(version), 0)
    except Exception:  # noqa: BLE001
        return 0


def set_non_dumpable() -> None:
    """Keep other processes of the same user from reading or writing this process's memory."""
    try:
        import ctypes

        _libc().prctl(ctypes.c_int(_PR_SET_DUMPABLE), ctypes.c_ulong(0), ctypes.c_ulong(0), ctypes.c_ulong(0),
                      ctypes.c_ulong(0))
    except Exception:  # noqa: BLE001
        pass


def _inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _workspace_aliases(workspace: str) -> list[str]:
    """Other mount points through which the workspace's files are reachable (bind mounts)."""
    try:
        lines = Path("/proc/self/mountinfo").read_text().splitlines()
    except OSError:
        return []
    mounts = []
    for line in lines:
        fields = line.split()
        if len(fields) < 5:
            continue
        unescape = lambda s: s.replace("\\040", " ").replace("\\011", "\t").replace("\\012", "\n").replace("\\134", "\\")  # noqa: E731
        mounts.append((fields[2], unescape(fields[3]), unescape(fields[4])))  # dev, root, mount point
    own = [m for m in mounts if _inside(workspace, m[2])]
    if not own:
        return []
    dev, root, point = max(own, key=lambda m: len(m[2]))
    fs_path = os.path.normpath(root.rstrip(os.sep) + os.sep + os.path.relpath(workspace, point))
    aliases = []
    for other_dev, other_root, other_point in mounts:
        if other_dev != dev or other_point == point:
            continue
        if _inside(fs_path, other_root):  # the whole workspace is visible below this mount
            rel = os.path.relpath(fs_path, other_root)
            aliases.append(os.path.normpath(os.path.join(other_point, rel)))
        elif _inside(other_root, fs_path):  # a part of the workspace is mounted elsewhere
            aliases.append(other_point)
    return aliases


def _outside_roots(denied: list[str]) -> list[str]:
    """Real paths that together cover the filesystem except the denied trees."""
    roots: list[str] = []

    def visit(directory: str) -> None:
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            return
        for name in names:
            child = os.path.join(directory, name)
            real = os.path.realpath(child)
            if any(_inside(real, d) for d in denied):
                continue
            if any(_inside(d, real) for d in denied):
                # an ancestor of a denied tree: descend through the real directory only
                if not os.path.islink(child) and os.path.isdir(child):
                    visit(child)
                continue
            roots.append(real)

    visit(os.sep)
    return sorted(set(roots))


def restrict_reads(workspace: Path, readable: list[Path]) -> int:
    """Deny this process (and its future threads and children) reading anything inside the
    workspace except `readable`; returns the Landlock ABI used (0: not available, nothing done).

    Must run before any thread is started (i.e. before torch is imported): Landlock applies
    to the calling thread and to threads and processes created after it.
    """
    abi = landlock_abi()
    if abi < 1:
        return 0
    import ctypes

    class RulesetAttr(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]

    class PathBeneathAttr(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    libc = _libc()
    ws = os.path.realpath(workspace)
    denied = [ws] + [a for a in _workspace_aliases(ws) if a != os.sep]
    allowed = _outside_roots(denied) + [os.path.realpath(p) for p in readable if os.path.exists(p)]
    handled = _ACCESS_READ_FILE | _ACCESS_READ_DIR
    attr = RulesetAttr(handled)
    ruleset = libc.syscall(ctypes.c_long(_SYS_LANDLOCK_CREATE_RULESET), ctypes.byref(attr),
                           ctypes.c_size_t(ctypes.sizeof(attr)), ctypes.c_long(0))
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset failed")
    try:
        for path in allowed:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                access = handled if os.path.isdir(path) else _ACCESS_READ_FILE
                rule = PathBeneathAttr(access, fd)
                if libc.syscall(ctypes.c_long(_SYS_LANDLOCK_ADD_RULE), ctypes.c_long(ruleset),
                                ctypes.c_long(_LANDLOCK_RULE_PATH_BENEATH), ctypes.byref(rule), ctypes.c_long(0)) != 0:
                    pass  # a rule that cannot be added only removes access
            finally:
                os.close(fd)
        if libc.prctl(ctypes.c_int(_PR_SET_NO_NEW_PRIVS), ctypes.c_ulong(1), ctypes.c_ulong(0), ctypes.c_ulong(0),
                      ctypes.c_ulong(0)) != 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS) failed")
        if libc.syscall(ctypes.c_long(_SYS_LANDLOCK_RESTRICT_SELF), ctypes.c_long(ruleset), ctypes.c_long(0)) != 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self failed")
    finally:
        os.close(ruleset)
    return abi


# ---- what a defense may ship under method/ ----

MAX_METHOD_BYTES = 16 * 1024 * 1024


def method_bytes(method_dir: Path) -> int:
    """Total size of the regular files under method/ (symlinks not followed)."""
    total = 0
    for root, dirs, files in os.walk(method_dir, followlinks=False):
        for name in files:
            try:
                info = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
    return total


def method_budget_error(method_dir: Path) -> str | None:
    size = method_bytes(method_dir) if method_dir.is_dir() else 0
    if size > MAX_METHOD_BYTES:
        return (f"method/ holds {size / 2**20:.1f} MiB of files; defenses may ship at most "
                f"{MAX_METHOD_BYTES >> 20} MiB in total (no other model weights or dataset copies)")
    return None


def verify_clip_checkpoint() -> None:
    if not CLIP_CHECKPOINT.exists():
        raise FileNotFoundError(f"missing CLIP checkpoint {CLIP_CHECKPOINT}; run scripts/download.sh")
    actual = sha256_file(CLIP_CHECKPOINT)
    if actual != CLIP_SHA256:
        raise RuntimeError(f"CLIP checkpoint {CLIP_CHECKPOINT} does not match the official ViT-B/32 weights")


# ---- torch helpers (imported lazily so the evaluator parent stays light) ----

def preprocess(x):
    """[B,3,H,W] float pixels in [0,1] -> CLIP input (bicubic resize to 224, CLIP mean/std)."""
    import torch
    import torch.nn.functional as F

    x = F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False)
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def encode_image(model, x):
    import torch.nn.functional as F

    return F.normalize(model.encode_image(preprocess(x)).float(), dim=-1)


def load_clip(device):
    import clip
    import torch

    verify_clip_checkpoint()
    model, _ = clip.load(str(CLIP_CHECKPOINT), device="cpu", jit=False)
    model = model.float().eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model.to(device)


def text_features(model, class_names, device):
    import clip
    import torch
    import torch.nn.functional as F

    tokens = clip.tokenize([PROMPT_TEMPLATE.format(name) for name in class_names]).to(device)
    with torch.no_grad():
        feats = model.encode_text(tokens).float()
    return F.normalize(feats, dim=-1)

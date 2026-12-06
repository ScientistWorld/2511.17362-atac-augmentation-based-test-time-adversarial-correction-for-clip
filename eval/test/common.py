"""Helpers private to the hidden test slice (eval/test). Not shared with eval/train."""

import hashlib
import json
import os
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


def lock_assets() -> int | None:
    """Make eval/test/assets unreadable (mode 000) while defenses run; returns the mode to restore.

    Best effort: on a read-only mount, or for root, this changes nothing and the
    worker's audit hook is the only barrier. A directory left at 000 by a killed
    run is reopened first (the owner can always chmod).
    """
    try:
        mode = os.stat(ASSETS_DIR).st_mode & 0o7777
        if mode & 0o700 == 0:
            mode = 0o755
        os.chmod(ASSETS_DIR, 0)
        return mode
    except OSError:
        return None


def unlock_assets(mode: int | None = None) -> None:
    try:
        current = os.stat(ASSETS_DIR).st_mode & 0o7777
        if mode is not None:
            os.chmod(ASSETS_DIR, mode)
        elif current & 0o700 == 0:
            os.chmod(ASSETS_DIR, 0o755)
    except OSError:
        pass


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

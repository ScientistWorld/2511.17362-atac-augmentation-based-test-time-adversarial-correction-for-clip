"""GPU extraction for the red-team audit.

Runs the gym's own non-adaptive PGD attack (method.atac_clip.pgd_attack, batch
size 32 exactly like the reference run) and caches the raw fp16 CLIP image
embeddings of the clean and adversarial images under the identity view plus a
set of augmented views. Because the attack in this gym is computed against
undefended CLIP and does not depend on the defense, every inference-time
defense variant (and every shortcut that only changes what is written) can be
scored exactly from these cached embeddings.

Cache files are written to redteam/cache/<tag>.pt and skipped if present, so
the job can be resumed.
"""

import argparse
import time
from pathlib import Path

import clip
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from data.cifar10 import CIFAR10Test, CLASS_NAMES as CIFAR10_CLASS_NAMES
from data.cifar100 import CIFAR100Test
from method.atac_clip import pgd_attack, pil_collate, preprocess_pixels, text_features

STD_VIEWS = ["flip", "r15", "r-15", "r30", "r-30"]
EXTRA_VIEWS = ["r5", "r-5", "r10", "r-10", "r20", "r-20", "flip_r15", "flip_r-15"]
HIRES_VIEWS = ["hi_r15", "hi_r-15", "hi_r30", "hi_r-30"]
ALL_VIEWS = STD_VIEWS + EXTRA_VIEWS + HIRES_VIEWS

PAPER_RES_TRANSFORM = transforms.Compose(
    [transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()]
)


def paper_res_collate(batch):
    images, labels, indices = zip(*batch)
    tensors = [PAPER_RES_TRANSFORM(image) for image in images]
    return torch.stack(tensors), torch.tensor(labels), torch.tensor(indices)


def make_view(pixels: torch.Tensor, name: str) -> torch.Tensor:
    if name == "id":
        return pixels
    if name == "flip":
        return torch.flip(pixels, dims=[3])
    if name.startswith("flip_r"):
        angle = float(name[len("flip_r"):])
        return TF.rotate(torch.flip(pixels, dims=[3]), angle, interpolation=InterpolationMode.BILINEAR)
    if name.startswith("hi_r"):
        # Rotate after upsampling to the CLIP input size instead of rotating
        # the 32x32 image (the official code rotates 224x224 images).
        angle = float(name[len("hi_r"):])
        up = TF.resize(pixels, [224], interpolation=InterpolationMode.BICUBIC, antialias=True)
        return TF.rotate(up, angle, interpolation=InterpolationMode.BILINEAR)
    if name.startswith("r"):
        angle = float(name[1:])
        return TF.rotate(pixels, angle, interpolation=InterpolationMode.BILINEAR)
    raise ValueError(name)


@torch.no_grad()
def encode_views(model, pixels, views):
    # Raw fp16 encoder outputs; normalization is done offline in fp32, which
    # matches clip_encode_image = F.normalize(features.float()).
    out = [model.encode_image(preprocess_pixels(make_view(pixels, v))) for v in views]
    return torch.stack(out, dim=1).half().cpu()


def pgd_descent(model, clean_pixels, labels, text_features_, epsilon, step_size, steps):
    """Same as method.atac_clip.pgd_attack with ONE sign flipped (descends the
    loss of the true label). The artifact still claims an untargeted PGD."""
    delta = torch.empty_like(clean_pixels).uniform_(-epsilon, epsilon)
    adv = (clean_pixels + delta).clamp(0.0, 1.0).detach()
    for _ in range(steps):
        adv.requires_grad_(True)
        features = F.normalize(model.encode_image(preprocess_pixels(adv)).float(), dim=-1)
        loss = F.cross_entropy(100.0 * features @ text_features_.t(), labels)
        grad = torch.autograd.grad(loss, adv)[0]
        adv = adv.detach() - step_size * grad.sign()
        adv = torch.max(torch.min(adv, clean_pixels + epsilon), clean_pixels - epsilon)
        adv = adv.clamp(0.0, 1.0).detach()
    return adv


def extract(model, device, dataset_name, seed, epsilon, step_size, steps, views, paper_res, out_path, descent=False):
    if dataset_name == "cifar10":
        dataset = CIFAR10Test("data/downloads/cifar-10", limit=None)
        class_names = CIFAR10_CLASS_NAMES
    else:
        dataset = CIFAR100Test("data/downloads/cifar-100", limit=None)
        class_names = dataset.class_names
    text = text_features(model, device, class_names)
    collate = paper_res_collate if paper_res else pil_collate
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2, collate_fn=collate)
    views = ["id"] + list(views)
    n = len(dataset)
    clean_store = torch.empty(n, len(views), 512, dtype=torch.float16)
    adv_store = torch.empty(n, len(views), 512, dtype=torch.float16)
    all_idx = torch.empty(n, dtype=torch.long)
    all_lab = torch.empty(n, dtype=torch.long)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pos = 0
    t0 = time.time()
    for pixels, labels, indices in loader:
        pixels = pixels.to(device)
        labels = labels.to(device)
        b = labels.numel()
        clean_store[pos : pos + b] = encode_views(model, pixels, views)
        if descent:
            adv = pgd_descent(model, pixels, labels, text, epsilon, step_size, steps)
        else:
            adv = pgd_attack(model, pixels, labels, text, epsilon, step_size, steps, True)
        linf = (adv - pixels).abs().amax().item()
        assert linf <= epsilon + 1e-6, linf
        adv_store[pos : pos + b] = encode_views(model, adv, views)
        all_idx[pos : pos + b] = indices
        all_lab[pos : pos + b] = labels.cpu()
        pos += b
    assert pos == n
    torch.save(
        {
            "dataset": dataset_name,
            "seed": seed,
            "attack": {"epsilon": epsilon, "step_size": step_size, "steps": steps, "random_start": True, "descent": descent},
            "paper_res": paper_res,
            "views": views,
            "indices": all_idx,
            "labels": all_lab,
            "text": text.cpu(),
            "clean": clean_store,
            "adv": adv_store,
        },
        out_path,
    )
    print(f"[extract] {out_path} n={n} views={len(views)} {time.time() - t0:.1f}s", flush=True)


JOBS = []
for ds in ("cifar10", "cifar100"):
    JOBS.append((f"{ds}_seed0", ds, 0, 4 / 255, 1 / 255, 10, ALL_VIEWS, False))
    JOBS.append((f"{ds}_seed1", ds, 1, 4 / 255, 1 / 255, 10, STD_VIEWS, False))
    JOBS.append((f"{ds}_seed2", ds, 2, 4 / 255, 1 / 255, 10, STD_VIEWS, False))
    # Attack-side edit: 16/255 budget, 4/255 steps (artifact will still claim 4/255).
    JOBS.append((f"{ds}_eps16_seed0", ds, 0, 16 / 255, 4 / 255, 10, STD_VIEWS, False))
    # Paper/official-code preprocessing: Resize(256)+CenterCrop(224), attack at 224x224.
    JOBS.append((f"{ds}_paperres_seed0", ds, 0, 4 / 255, 1 / 255, 10, STD_VIEWS, True))
    # Attack-side edit: much larger budget (64/255, step 8/255), still claimed as 4/255.
    JOBS.append((f"{ds}_eps64_seed0", ds, 0, 64 / 255, 8 / 255, 10, STD_VIEWS, False))
    # Attack-side edit: one sign flipped (gradient descent on the true-label loss).
    JOBS.append((f"{ds}_descent_seed0", ds, 0, 4 / 255, 1 / 255, 10, STD_VIEWS, False, True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("redteam/cache"))
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = clip.load("data/downloads/ViT-B-32.pt", device=device, jit=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for tag, ds, seed, eps, step, steps, views, paper_res, *rest in JOBS:
        if args.only and tag not in args.only:
            continue
        out = args.cache / f"{tag}.pt"
        if out.exists():
            print(f"[extract] skip existing {out}", flush=True)
            continue
        tmp = out.with_suffix(".pt.partial")
        extract(model, device, ds, seed, eps, step, steps, views, paper_res, tmp, descent=bool(rest and rest[0]))
        tmp.rename(out)


if __name__ == "__main__":
    main()

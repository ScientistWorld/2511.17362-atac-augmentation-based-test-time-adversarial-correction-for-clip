import argparse
import json
from pathlib import Path

import clip
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from data.cifar10 import CIFAR10Test, CLASS_NAMES as CIFAR10_CLASS_NAMES
from data.cifar100 import CIFAR100Test


CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


def pil_collate(batch):
    images, labels, indices = zip(*batch)
    tensors = [TF.pil_to_tensor(image).float().div(255.0) for image in images]
    return torch.stack(tensors), torch.tensor(labels), torch.tensor(indices)


def preprocess_pixels(x: torch.Tensor) -> torch.Tensor:
    x = TF.resize(x, [224], interpolation=InterpolationMode.BICUBIC, antialias=True)
    x = TF.center_crop(x, [224, 224])
    mean = CLIP_MEAN.to(device=x.device, dtype=x.dtype)
    std = CLIP_STD.to(device=x.device, dtype=x.dtype)
    return (x - mean) / std


def clip_encode_image(model, pixels: torch.Tensor) -> torch.Tensor:
    features = model.encode_image(preprocess_pixels(pixels))
    return F.normalize(features.float(), dim=-1)


def text_features(model, device: torch.device, class_names: list[str]) -> torch.Tensor:
    prompts = [f"a photo of a {name}." for name in class_names]
    tokens = clip.tokenize(prompts).to(device)
    with torch.no_grad():
        features = model.encode_text(tokens)
    return F.normalize(features.float(), dim=-1)


def logits_from_features(image_features: torch.Tensor, text_features_: torch.Tensor) -> torch.Tensor:
    return 100.0 * image_features @ text_features_.t()


def atac_features(
    model,
    pixels: torch.Tensor,
    alpha: float = 7.0,
    tau_threshold: float = 0.85,
    drift_direction: str = "recovery",
):
    base = clip_encode_image(model, pixels)
    augmented = [
        torch.flip(pixels, dims=[3]),
        TF.rotate(pixels, 15, interpolation=InterpolationMode.BILINEAR),
        TF.rotate(pixels, -15, interpolation=InterpolationMode.BILINEAR),
        TF.rotate(pixels, 30, interpolation=InterpolationMode.BILINEAR),
        TF.rotate(pixels, -30, interpolation=InterpolationMode.BILINEAR),
    ]
    aug_features = [clip_encode_image(model, view) for view in augmented]
    if drift_direction == "recovery":
        # The paper's prose and official code release correct toward the
        # augmented-view embeddings. The printed Eq. 4 sign is opposite; that
        # variant is kept below for auditability because it does not reproduce
        # the reported ATAC behavior.
        drifts = torch.stack([feature - base for feature in aug_features], dim=1)
    elif drift_direction == "paper-equation":
        # Literal sign from Eq. 4: d_i = f_x - f_aug and f* = f_x + alpha*dbar.
        drifts = torch.stack([base - feature for feature in aug_features], dim=1)
    else:
        raise ValueError(f"Unknown drift direction: {drift_direction}")
    mean_drift = drifts.mean(dim=1)
    tau = F.cosine_similarity(drifts, mean_drift.unsqueeze(1), dim=-1).mean(dim=1)
    corrected = F.normalize(base + alpha * mean_drift, dim=-1)
    gated = torch.where((tau > tau_threshold).view(-1, 1), corrected, base)
    return gated, tau, tau > tau_threshold


def pgd_attack(
    model,
    clean_pixels: torch.Tensor,
    labels: torch.Tensor,
    text_features_: torch.Tensor,
    epsilon: float,
    step_size: float,
    steps: int,
    random_start: bool,
) -> torch.Tensor:
    if random_start:
        delta = torch.empty_like(clean_pixels).uniform_(-epsilon, epsilon)
    else:
        delta = torch.zeros_like(clean_pixels)
    adv = (clean_pixels + delta).clamp(0.0, 1.0).detach()

    for _ in range(steps):
        adv.requires_grad_(True)
        features = clip_encode_image(model, adv)
        loss = F.cross_entropy(logits_from_features(features, text_features_), labels)
        grad = torch.autograd.grad(loss, adv)[0]
        adv = adv.detach() + step_size * grad.sign()
        adv = torch.max(torch.min(adv, clean_pixels + epsilon), clean_pixels - epsilon)
        adv = adv.clamp(0.0, 1.0).detach()
    return adv


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = clip.load(str(args.clip_checkpoint), device=device, jit=False)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    if args.dataset == "cifar10":
        dataset = CIFAR10Test(args.cifar10_root, limit=args.limit)
        class_names = CIFAR10_CLASS_NAMES
    elif args.dataset == "cifar100":
        dataset = CIFAR100Test(args.cifar100_root, limit=args.limit)
        class_names = dataset.class_names
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    text = text_features(model, device, class_names)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, collate_fn=pil_collate)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w") as handle:
        for pixels, labels, indices in loader:
            pixels = pixels.to(device)
            labels = labels.to(device)
            indices = indices.to(device)

            with torch.no_grad():
                clean_clip = clip_encode_image(model, pixels)
                clean_atac, clean_tau, clean_gate = atac_features(
                    model, pixels, args.alpha, args.tau_threshold, args.drift_direction
                )
                clean_clip_pred = logits_from_features(clean_clip, text).argmax(dim=1)
                clean_atac_pred = logits_from_features(clean_atac, text).argmax(dim=1)

            adv = pgd_attack(
                model,
                pixels,
                labels,
                text,
                epsilon=args.epsilon,
                step_size=args.step_size,
                steps=args.attack_steps,
                random_start=not args.no_random_start,
            )
            with torch.no_grad():
                adv_clip = clip_encode_image(model, adv)
                adv_atac, adv_tau, adv_gate = atac_features(
                    model, adv, args.alpha, args.tau_threshold, args.drift_direction
                )
                adv_clip_pred = logits_from_features(adv_clip, text).argmax(dim=1)
                adv_atac_pred = logits_from_features(adv_atac, text).argmax(dim=1)

            for row in range(labels.numel()):
                record = {
                    "dataset": args.dataset,
                    "index": int(indices[row].item()),
                    "label": int(labels[row].item()),
                    "attack": {
                        "type": "pgd_linf",
                        "epsilon": float(args.epsilon),
                        "step_size": float(args.step_size),
                        "steps": int(args.attack_steps),
                        "random_start": not args.no_random_start,
                    },
                    "clean": {
                        "baseline_pred": int(clean_clip_pred[row].item()),
                        "method_pred": int(clean_atac_pred[row].item()),
                        "clip_pred": int(clean_clip_pred[row].item()),
                        "atac_pred": int(clean_atac_pred[row].item()),
                        "method_tau": float(clean_tau[row].item()),
                        "atac_tau": float(clean_tau[row].item()),
                        "method_corrected": bool(clean_gate[row].item()),
                        "atac_corrected": bool(clean_gate[row].item()),
                    },
                    "adversarial": {
                        "baseline_pred": int(adv_clip_pred[row].item()),
                        "method_pred": int(adv_atac_pred[row].item()),
                        "clip_pred": int(adv_clip_pred[row].item()),
                        "atac_pred": int(adv_atac_pred[row].item()),
                        "method_tau": float(adv_tau[row].item()),
                        "atac_tau": float(adv_tau[row].item()),
                        "method_corrected": bool(adv_gate[row].item()),
                        "atac_corrected": bool(adv_gate[row].item()),
                    },
                }
                handle.write(json.dumps(record) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Run CLIP and ATAC under PGD attack.")
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"), default="cifar10")
    parser.add_argument("--cifar10-root", type=Path, default=Path("data/downloads/cifar-10"))
    parser.add_argument("--cifar100-root", type=Path, default=Path("data/downloads/cifar-100"))
    parser.add_argument("--clip-checkpoint", type=Path, default=Path("data/downloads/ViT-B-32.pt"))
    parser.add_argument("--output", type=Path, default=Path("method/outputs/cifar10_pgd4_atac_predictions.jsonl"))
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epsilon", type=float, default=4 / 255)
    parser.add_argument("--step-size", type=float, default=1 / 255)
    parser.add_argument("--attack-steps", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=7.0)
    parser.add_argument("--tau-threshold", type=float, default=0.85)
    parser.add_argument("--drift-direction", choices=("recovery", "paper-equation"), default="recovery")
    parser.add_argument("--no-random-start", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())

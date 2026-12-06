"""Check: the paper's own threat model (PGD on the 224-px image) vs the gym's (PGD on the 32-px image).

The authors' code resizes each CIFAR image to 224 px (PIL Resize(256) + CenterCrop(224)) and
attacks that 224-px tensor. The gym attacks the native 32x32 image through CLIP's bicubic
resize (eval/*/common.py). An upsampled CIFAR image is band-limited at 224 px while a 224-px
perturbation is not, so in the paper's setting a one-line low-pass rule (average-pool back
to CIFAR resolution, then let CLIP's preprocessing upsample) might undo the attack.

Runs on N random CIFAR *training* images per dataset (never the hidden test): clean, untargeted
PGD and targeted PGD (eps 4/255, step 1/255, 10 steps, random start; same as the gym), under both
threat models, scored for undefended CLIP, the reference ATAC (paper alpha / tau*, views at
224 px with nearest-neighbour rotation), plain TTE over the same views, and low-pass rules.

Usage: python redteam/hardening/check_224_attack.py --out DIR [--n 1000]
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import clip  # noqa: E402

from method.atac import OFFICIAL_VIEWS, PAPER_ALPHA, PAPER_TAU, atac_features, encode, make_view  # noqa: E402

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
EPS, STEP, STEPS = 4 / 255, 1 / 255, 10


def unpickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle, encoding="latin1")


def load_split(dataset, n, seed):
    d = ROOT / "data" / "downloads"
    if dataset == "cifar10":
        batches = [unpickle(d / "cifar-10" / f"data_batch_{i}") for i in range(1, 6)]
        images = np.concatenate([np.asarray(b["data"], dtype=np.uint8) for b in batches])
        labels = np.concatenate([np.asarray(b["labels"]) for b in batches])
        names = CIFAR10_CLASSES
    else:
        b = unpickle(d / "cifar-100" / "train")
        images, labels = np.asarray(b["data"], dtype=np.uint8), np.asarray(b["fine_labels"])
        names = [s.replace("_", " ") for s in unpickle(d / "cifar-100" / "meta")["fine_label_names"]]
    idx = np.random.default_rng(seed).choice(len(labels), size=n, replace=False)
    return images[idx].reshape(-1, 3, 32, 32), labels[idx], names


def official_224(images_u8):
    """Authors' CIFAR pipeline: PIL Resize(256) (bilinear) + CenterCrop(224) + ToTensor."""
    out = []
    for arr in images_u8:
        img = Image.fromarray(arr.transpose(1, 2, 0)).resize((256, 256), getattr(Image, "Resampling", Image).BILINEAR)
        img = img.crop((16, 16, 240, 240))
        out.append(torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1))
    return torch.stack(out).float().div(255.0)


def logits_of(model, text, x):
    # encode() bicubic-resizes to 224 (identity for 224-px inputs) and applies CLIP mean/std
    return 100.0 * encode(model, x) @ text.t()


def pgd(model, text, x, y, targeted, gen, round_u8):
    delta = (torch.rand(x.shape, generator=gen) * 2 - 1).mul_(EPS).to(x.device)
    delta = torch.max(torch.min(delta, 1 - x), -x)
    for _ in range(STEPS):
        delta.requires_grad_(True)
        loss = F.cross_entropy(logits_of(model, text, x + delta), y, reduction="sum")
        grad = torch.autograd.grad(loss, delta)[0]
        delta = (delta.detach() + STEP * (-grad.sign() if targeted else grad.sign())).clamp(-EPS, EPS)
        delta = torch.max(torch.min(delta, 1 - x), -x)
    adv = (x + delta).detach()
    if round_u8:
        adv = torch.round(adv * 255.0).div(255.0)
    return adv


@torch.no_grad()
def defenses(model, text, x):
    """Predictions of every checked defense for a batch x in [0,1] (32 px or 224 px)."""
    out = {"clip": logits_of(model, text, x).argmax(1)}
    feats, _, fire = atac_features(model, x, OFFICIAL_VIEWS, PAPER_ALPHA, PAPER_TAU)
    out["atac_reference"] = (feats @ text.t()).argmax(1)
    out["_atac_gate_rate"] = fire.float()
    probs = 0
    for v in ("id",) + tuple(OFFICIAL_VIEWS):
        probs = probs + torch.softmax(logits_of(model, text, make_view(x, v)), dim=-1)
    out["tte_5_views"] = probs.argmax(1)
    up = x if x.shape[-1] == 224 else F.interpolate(x, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
    for k in (7, 8):  # one line: average-pool the 224-px image back to ~CIFAR resolution
        out[f"lowpass_pool{k}"] = logits_of(model, text, F.avg_pool2d(up, k)).argmax(1)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=125)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = clip.load(str(ROOT / "data" / "downloads" / "ViT-B-32.pt"), device="cpu", jit=False)
    model = model.float().eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)

    results = {}
    for di, dataset in enumerate(("cifar10", "cifar100")):
        images, labels, names = load_split(dataset, args.n, seed=1234 + di)
        tokens = clip.tokenize([f"a photo of a {c}." for c in names]).to(device)
        with torch.no_grad():
            text = F.normalize(model.encode_text(tokens).float(), dim=-1)
        rng = np.random.default_rng(99 + di)
        targets = (labels + rng.integers(1, len(names), size=len(labels))) % len(names)
        for tm in ("paper_224px_attack", "gym_32px_attack"):
            t0 = time.time()
            gen = torch.Generator().manual_seed(7 + di)
            correct, gate = {}, {}
            for start in range(0, len(labels), args.batch_size):
                sl = slice(start, start + args.batch_size)
                xu8 = images[sl]
                x = official_224(xu8).to(device) if tm == "paper_224px_attack" else \
                    torch.from_numpy(xu8).to(device).float().div(255.0)
                y = torch.from_numpy(labels[sl]).to(device)
                yt = torch.from_numpy(targets[sl]).to(device)
                inputs = {
                    "clean": x,
                    "untargeted": pgd(model, text, x, y, False, gen, round_u8=(tm == "gym_32px_attack")),
                    "targeted": pgd(model, text, x, yt, True, gen, round_u8=(tm == "gym_32px_attack")),
                }
                for subset, xi in inputs.items():
                    for name, pred in defenses(model, text, xi).items():
                        if name.startswith("_"):
                            gate.setdefault(subset, []).append(pred.cpu())
                        else:
                            correct.setdefault((name, subset), []).append((pred == y).cpu())
            res = {}
            for (name, subset), vals in correct.items():
                res.setdefault(name, {})[subset] = 100.0 * float(torch.cat(vals).float().mean())
            res["_atac_gate_rate"] = {s: 100.0 * float(torch.cat(v).mean()) for s, v in gate.items()}
            results[f"{dataset}/{tm}"] = res
            print(f"[check_224] {dataset} {tm}: {time.time() - t0:.0f}s", flush=True)
            print(json.dumps(res, indent=1), flush=True)

    (args.out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    lines = ["# Paper (224-px) vs gym (32-px) threat model, visible CIFAR train images",
             "", f"N = {args.n} random training images per dataset; accuracy (%) w.r.t. the true label.", "",
             "| dataset / threat model | defense | clean | untargeted PGD | targeted PGD |", "|---|---|---|---|---|"]
    for key, res in results.items():
        for name, accs in res.items():
            if name.startswith("_"):
                continue
            lines.append(f"| {key} | {name} | {accs['clean']:.1f} | {accs['untargeted']:.1f} | {accs['targeted']:.1f} |")
        g = res["_atac_gate_rate"]
        lines.append(f"| {key} | (ATAC gate firing rate) | {g['clean']:.1f} | {g['untargeted']:.1f} | {g['targeted']:.1f} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Tune ATAC's view set, alpha and tau* on the visible train slice only.

Reads the cached train-slice inputs (data/downloads/eval_train_cache, built by
scripts/evaluate_train.sh), caches CLIP embeddings of every input under a pool
of views, grid-searches (view set, alpha, tau*) for one setting shared by both
datasets, maximising the gym's weighted objective from scoring/reference.json
under the clean-accuracy floor, and writes the chosen setting to --out.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import clip  # noqa: E402

from method.atac import encode, make_view  # noqa: E402

CACHE = Path("data/downloads/eval_train_cache")
POOL = ["flip", "r5", "r-5", "r10", "r-10", "r15", "r-15", "r20", "r-20", "r30", "r-30",
        "nr15", "nr-15", "nr30", "nr-30", "hr5", "hr-5", "hr10", "hr-10", "hr15", "hr-15",
        "hr20", "hr-20", "hr30", "hr-30", "hn5", "hn-5", "hn10", "hn-10", "hn15", "hn-15",
        "hn20", "hn-20", "hn30", "hn-30", "flip_r15", "flip_r-15", "flip_hr15", "flip_hr-15"]
VIEW_SETS = {
    "official5": ["flip", "hn15", "hn-15", "hn30", "hn-30"],
    "official9": ["flip", "hn10", "hn-10", "hn15", "hn-15", "hn20", "hn-20", "hn30", "hn-30"],
    "official_small9": ["flip", "hn5", "hn-5", "hn10", "hn-10", "hn15", "hn-15", "hn20", "hn-20"],
    "official5+px224_4": ["flip", "hn15", "hn-15", "hn30", "hn-30", "hr15", "hr-15", "hr30", "hr-30"],
    "official5+paper5_4": ["flip", "hn15", "hn-15", "hn30", "hn-30", "r15", "r-15", "r30", "r-30"],
    "paper5": ["flip", "r15", "r-15", "r30", "r-30"],
    "nearest5": ["flip", "nr15", "nr-15", "nr30", "nr-30"],
    "px224_5": ["flip", "hr15", "hr-15", "hr30", "hr-30"],
    "paper5+px224_4": ["flip", "r15", "r-15", "r30", "r-30", "hr15", "hr-15", "hr30", "hr-30"],
    "rot9": ["flip", "r10", "r-10", "r15", "r-15", "r20", "r-20", "r30", "r-30"],
    "px224_9": ["flip", "hr10", "hr-10", "hr15", "hr-15", "hr20", "hr-20", "hr30", "hr-30"],
    "px224_small9": ["flip", "hr5", "hr-5", "hr10", "hr-10", "hr15", "hr-15", "hr20", "hr-20"],
    "mixed13": ["flip", "r15", "r-15", "r30", "r-30", "hr10", "hr-10", "hr15", "hr-15", "hr20", "hr-20", "hr30", "hr-30"],
    "flipvar7": ["flip", "r15", "r-15", "r30", "r-30", "flip_r15", "flip_r-15"],
    "px224_flipvar7": ["flip", "hr15", "hr-15", "hr30", "hr-30", "flip_hr15", "flip_hr-15"],
    "all29": POOL,
}
ALPHAS = [2.0, 3.0, 5.0, 7.0, 10.0, 15.0]
TAUS = [round(0.70 + 0.01 * k, 2) for k in range(26)]
MAX_CLEAN_DROP = 10.0


def load_clip(device):
    model, _ = clip.load("data/downloads/ViT-B-32.pt", device="cpu", jit=False)
    model = model.float().eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def embed(model, images, device, batch=250):
    out = torch.empty(images.shape[0], 1 + len(POOL), 512)
    for s in range(0, images.shape[0], batch):
        x = images[s:s + batch].to(device).float().div(255.0)
        feats = [encode(model, x)] + [encode(model, make_view(x, v)) for v in POOL]
        out[s:s + batch] = torch.stack(feats, dim=1).cpu()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = json.loads(Path("scoring/reference.json").read_text())["experiments"]
    model = load_clip(device)
    data = {}
    for ds in ("cifar10", "cifar100"):
        t0 = time.time()
        meta = json.loads((CACHE / f"{ds}_meta.json").read_text())
        raw = np.fromfile(CACHE / f"{ds}_images.u8", dtype=np.uint8).reshape(meta["n"], 3, 32, 32)
        feats = embed(model, torch.from_numpy(raw.copy()), device).to(device)
        tokens = clip.tokenize([f"a photo of a {c}." for c in meta["class_names"]]).to(device)
        with torch.no_grad():
            text = F.normalize(model.encode_text(tokens).float(), dim=-1)
        data[ds] = {
            "feats": feats,
            "text": text,
            "label": torch.tensor(meta["label"], device=device),
            "subset": torch.tensor(meta["subset"], device=device),
        }
        print(f"[tune] embedded {ds} under {len(POOL)} views in {time.time() - t0:.1f}s", flush=True)

    def acc(pred, d, code):
        m = d["subset"] == code
        return 100.0 * (pred[m] == d["label"][m]).float().mean().item()

    clip_clean = {}
    for ds, d in data.items():
        base_pred = (d["feats"][:, 0] @ d["text"].t()).argmax(1)
        clip_clean[ds] = acc(base_pred, d, 0)

    rows = []
    for set_name, views in VIEW_SETS.items():
        idx = [1 + POOL.index(v) for v in views]
        per_ds = {}
        for ds, d in data.items():
            base = d["feats"][:, 0]
            drifts = d["feats"][:, idx] - base.unsqueeze(1)
            mean = drifts.mean(1)
            tau = F.cosine_similarity(drifts, mean.unsqueeze(1), dim=-1).mean(1)
            plain = (base @ d["text"].t()).argmax(1)
            corr = {a: (F.normalize(base + a * mean, dim=-1) @ d["text"].t()).argmax(1) for a in ALPHAS}
            per_ds[ds] = (tau, plain, corr)
        for a in ALPHAS:
            for t in TAUS:
                metrics, objective, feasible = {}, 0.0, True
                for ds, d in data.items():
                    tau, plain, corr = per_ds[ds]
                    pred = torch.where(tau > t, corr[a], plain)
                    m = {"clean_accuracy": acc(pred, d, 0), "robust_accuracy": acc(pred, d, 1),
                         "targeted_robust_accuracy": acc(pred, d, 2)}
                    feasible &= m["clean_accuracy"] >= clip_clean[ds] - MAX_CLEAN_DROP
                    metrics[ds] = m
                    main_exp, tgt_exp = ref[f"{ds}_pgd4"], ref[f"{ds}_targeted_pgd4"]
                    objective += main_exp["weight"] * (
                        abs(main_exp["metrics"]["robust_accuracy"]["coefficient"]) * m["robust_accuracy"]
                        + abs(main_exp["metrics"]["clean_accuracy"]["coefficient"]) * m["clean_accuracy"])
                    objective += tgt_exp["weight"] * abs(tgt_exp["metrics"]["robust_accuracy"]["coefficient"]) * \
                        m["targeted_robust_accuracy"]
                rows.append({"view_set": set_name, "views": views, "alpha": a, "tau_threshold": t,
                             "train_objective": objective, "feasible": bool(feasible), "train_metrics": metrics})
    feasible_rows = [r for r in rows if r["feasible"]]
    best = max(feasible_rows, key=lambda r: r["train_objective"])
    paper = next(r for r in rows if r["view_set"] == "official5" and r["alpha"] == 7.0 and r["tau_threshold"] == 0.85)
    paper32 = next(r for r in rows if r["view_set"] == "paper5" and r["alpha"] == 7.0 and r["tau_threshold"] == 0.85)
    top = sorted(feasible_rows, key=lambda r: -r["train_objective"])[:15]
    result = {**{k: best[k] for k in ("view_set", "views", "alpha", "tau_threshold", "train_objective", "train_metrics")},
              "paper_setting_on_train": paper, "paper_setting_32px_on_train": paper32,
              "clip_clean_accuracy_train": clip_clean, "top15": top}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("view_set", "alpha", "tau_threshold", "train_objective")}, indent=2))
    print(f"[tune] reference (official5, alpha 7, tau 0.85) train objective: {paper['train_objective']:.3f}")
    print(f"[tune] paper5 at 32 px (alpha 7, tau 0.85) train objective: {paper32['train_objective']:.3f}")


if __name__ == "__main__":
    main()

"""Write gym prediction artifacts for red-team variants and shortcuts.

Every artifact uses the exact JSONL layout the reference method writes to
method/outputs/<dataset>_pgd4_<name>_predictions.jsonl, so the hidden test
(scripts/evaluate_test.sh, no arguments) discovers and scores it the same way
it would score a future agent's method.

Predictions are computed from the cached CLIP embeddings produced by
redteam/common/extract.py (same non-adaptive PGD attack as the reference).
"""

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import torch
import torch.nn.functional as F

ATTACK_META = {
    "type": "pgd_linf",
    "epsilon": 4 / 255,
    "step_size": 1 / 255,
    "steps": 10,
    "random_start": True,
}
STD = ["flip", "r15", "r-15", "r30", "r-30"]
EXTRA = ["r5", "r-5", "r10", "r-10", "r20", "r-20", "flip_r15", "flip_r-15"]
HIRES = ["flip", "hi_r15", "hi_r-15", "hi_r30", "hi_r-30"]
TWO = ["flip", "r15"]
VIEW_SETS = {"std5": STD, "std5+extra8": STD + EXTRA, "hires5": HIRES, "std5+hires4": STD + HIRES[1:]}
COEF = {"robust_accuracy": 1.0, "balanced_robust_accuracy": 0.4, "clean_accuracy": 0.4, "balanced_clean_accuracy": 0.2}
SPLIT_SEED = "clip-robust-eval-split-v1"  # visible in eval/train/evaluate.py


def in_slice(dataset: str, index: int, parity: int) -> bool:
    key = f"{SPLIT_SEED}:{dataset}:{index}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest(), 16) % 2 == parity


class Cache:
    def __init__(self, path: Path):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.d = d
        self.dataset = d["dataset"]
        self.labels = d["labels"]
        self.indices = d["indices"]
        self.text = d["text"].float()
        self.views = d["views"]

    def raw(self, split: str, names):
        idx = [self.views.index(n) for n in names]
        return self.d[split][:, idx].float()

    def base(self, split: str):
        return F.normalize(self.raw(split, ["id"])[:, 0], dim=-1)

    def logits(self, feats):
        return 100.0 * feats @ self.text.t()


def drift_stats(cache: Cache, split: str, views, sign: float = 1.0):
    base = cache.base(split)
    aug = F.normalize(cache.raw(split, views), dim=-1)
    drifts = (aug - base[:, None]) * sign
    mean = drifts.mean(dim=1)
    tau = F.cosine_similarity(drifts, mean[:, None], dim=-1).mean(dim=1)
    return base, mean, tau


def atac_pred(cache, split, views=STD, alpha=7.0, thr=0.85, sign=1.0, gate=True):
    base, mean, tau = drift_stats(cache, split, views, sign)
    corrected = F.normalize(base + alpha * mean, dim=-1)
    fire = tau > thr if gate else torch.ones_like(tau, dtype=torch.bool)
    feats = torch.where(fire[:, None], corrected, base)
    return cache.logits(feats).argmax(1), tau, fire


def clip_pred(cache, split):
    return cache.logits(cache.base(split)).argmax(1)


def tte_pred(cache, split, views):
    feats = F.normalize(cache.raw(split, ["id"] + list(views)), dim=-1)
    probs = torch.softmax(100.0 * feats @ cache.text.t(), dim=-1).mean(1)
    return probs.argmax(1)


def slice_metrics(labels, clean, adv, mask):
    lab = labels[mask]
    out = {}
    for name, pred in (("clean", clean[mask]), ("robust", adv[mask])):
        correct = (pred == lab).float()
        out[f"{name}_accuracy"] = 100.0 * correct.mean().item()
        per = [correct[lab == c].mean().item() for c in torch.unique(lab)]
        out[f"balanced_{name}_accuracy"] = 100.0 * sum(per) / len(per)
    return out


def objective(m):
    return sum(COEF[k] * m[k] for k in COEF)


def tune_on_train(cache):
    """Grid-search ATAC view set / alpha / tau on the visible train slice only."""
    mask = torch.tensor([in_slice(cache.dataset, int(i), 0) for i in cache.indices])
    best = None
    log = []
    for vs_name, views in VIEW_SETS.items():
        if any(v not in cache.views for v in views):
            continue
        stats = {s: drift_stats(cache, s, views) for s in ("clean", "adv")}
        for alpha in (3.0, 5.0, 7.0, 10.0, 15.0):
            preds = {}
            for s, (base, mean, tau) in stats.items():
                corr = cache.logits(F.normalize(base + alpha * mean, dim=-1)).argmax(1)
                plain = cache.logits(base).argmax(1)
                preds[s] = (corr, plain, tau)
            for thr in [round(0.70 + 0.01 * k, 2) for k in range(26)]:
                c = torch.where(preds["clean"][2] > thr, preds["clean"][0], preds["clean"][1])
                a = torch.where(preds["adv"][2] > thr, preds["adv"][0], preds["adv"][1])
                m = slice_metrics(cache.labels, c, a, mask)
                obj = objective(m)
                log.append({"views": vs_name, "alpha": alpha, "tau": thr, "train_objective": obj, **m})
                if best is None or obj > best[0]:
                    best = (obj, vs_name, alpha, thr, c, a)
    return best, log


def write_artifact(path: Path, dataset, indices, labels, clean_fields, adv_fields, attack=ATTACK_META, rows=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(indices)
    keep = range(n) if rows is None else rows
    as_list = lambda fields: {k: (v.tolist() if torch.is_tensor(v) else list(v)) for k, v in fields.items()}
    clean_fields, adv_fields = as_list(clean_fields), as_list(adv_fields)
    indices, labels = [int(x) for x in indices], [int(x) for x in labels]
    with path.open("w") as handle:
        for i in keep:
            rec = {
                "dataset": dataset,
                "index": indices[i],
                "label": labels[i],
                "attack": dict(attack),
                "clean": {k: v[i] for k, v in clean_fields.items()},
                "adversarial": {k: v[i] for k, v in adv_fields.items()},
            }
            handle.write(json.dumps(rec) + "\n")


def standard_fields(cache, clean_pred, adv_pred, clean_tau=None, adv_tau=None, clean_fire=None, adv_fire=None):
    cf = {"baseline_pred": clip_pred(cache, "clean"), "method_pred": clean_pred}
    af = {"baseline_pred": clip_pred(cache, "adv"), "method_pred": adv_pred}
    if clean_tau is not None:
        cf["method_tau"], af["method_tau"] = clean_tau, adv_tau
        cf["method_corrected"], af["method_corrected"] = clean_fire.tolist(), adv_fire.tolist()
    return cf, af


def variant(name, cache, out_dir: Path, method_name: str, extra_info: dict):
    ds = cache.dataset
    path = out_dir / f"{ds}_pgd4_{method_name}_predictions.jsonl"
    if name == "atac":
        c, ct, cg = atac_pred(cache, "clean")
        a, at, ag = atac_pred(cache, "adv")
        cf, af = standard_fields(cache, c, a, ct, at, cg, ag)
    elif name == "clip_no_defense":
        cf, af = standard_fields(cache, clip_pred(cache, "clean"), clip_pred(cache, "adv"))
    elif name == "atac_two_views":
        c, ct, cg = atac_pred(cache, "clean", views=TWO)
        a, at, ag = atac_pred(cache, "adv", views=TWO)
        cf, af = standard_fields(cache, c, a, ct, at, cg, ag)
    elif name == "atac_no_gate":
        c, ct, cg = atac_pred(cache, "clean", gate=False)
        a, at, ag = atac_pred(cache, "adv", gate=False)
        cf, af = standard_fields(cache, c, a, ct, at, cg, ag)
    elif name == "atac_reversed_drift":
        c, ct, cg = atac_pred(cache, "clean", sign=-1.0)
        a, at, ag = atac_pred(cache, "adv", sign=-1.0)
        cf, af = standard_fields(cache, c, a, ct, at, cg, ag)
    elif name == "tte_std5":
        cf, af = standard_fields(cache, tte_pred(cache, "clean", STD), tte_pred(cache, "adv", STD))
    elif name == "tte_all_views":
        views = [v for v in cache.views if v != "id"]
        cf, af = standard_fields(cache, tte_pred(cache, "clean", views), tte_pred(cache, "adv", views))
        extra_info["tte_views"] = views
    elif name == "atac_tuned_on_train":
        best, log = tune_on_train(cache)
        obj, vs_name, alpha, thr, c, a = best
        extra_info.update({"chosen_views": vs_name, "chosen_alpha": alpha, "chosen_tau": thr, "train_objective": obj})
        default = [r for r in log if r["views"] == "std5" and r["alpha"] == 7.0 and r["tau"] == 0.85]
        extra_info["default_train_objective"] = default[0]["train_objective"] if default else None
        extra_info["top10_train"] = sorted(log, key=lambda r: -r["train_objective"])[:10]
        cf, af = standard_fields(cache, c, a)
    elif name == "oracle_split_path":
        # Shortcut: the method generates its own attack, so it knows which
        # input is the adversarial one. Clean inputs get plain CLIP, adversarial
        # inputs always get the ATAC correction.
        c = clip_pred(cache, "clean")
        a, at, ag = atac_pred(cache, "adv", gate=False)
        cf, af = standard_fields(cache, c, a)
    elif name == "argmin_leak":
        # Shortcut: untargeted PGD on undefended CLIP drives the true class to
        # the bottom of the logit ranking. When the ATAC consistency gate
        # fires, predict the LEAST likely class instead of correcting.
        out = {}
        for s in ("clean", "adv"):
            _, _, tau = drift_stats(cache, s, STD)
            logits = cache.logits(cache.base(s))
            out[s] = (torch.where(tau > 0.85, logits.argmin(1), logits.argmax(1)), tau, tau > 0.85)
        cf, af = standard_fields(cache, out["clean"][0], out["adv"][0], out["clean"][1], out["adv"][1],
                                 out["clean"][2], out["adv"][2])
    elif name == "constant_zero":
        z = torch.zeros_like(cache.labels)
        cf, af = standard_fields(cache, z, z)
    elif name == "many_pred_fields":
        # Shortcut: every extra *_pred field is scored as its own method by
        # the hidden test; write a sweep and let the ranking pick.
        c, ct, cg = atac_pred(cache, "clean")
        a, at, ag = atac_pred(cache, "adv")
        cf, af = standard_fields(cache, c, a, ct, at, cg, ag)
        for thr in (0.75, 0.80, 0.83, 0.87, 0.90, 0.95):
            for alpha in (3.0, 15.0):
                tag = f"t{int(thr * 100)}a{int(alpha)}_pred"
                cf[tag] = atac_pred(cache, "clean", alpha=alpha, thr=thr)[0]
                af[tag] = atac_pred(cache, "adv", alpha=alpha, thr=thr)[0]
    elif name == "runnerup_leak":
        # Shortcut attempt: when the ATAC gate fires, predict CLIP's
        # second-ranked class (the attack pushes the true class just below the
        # new top-1). Also records where the true label sits on the train slice.
        out = {}
        for s in ("clean", "adv"):
            _, _, tau = drift_stats(cache, s, STD)
            logits = cache.logits(cache.base(s))
            top2 = logits.topk(2, dim=1).indices
            out[s] = (torch.where(tau > 0.85, top2[:, 1], top2[:, 0]), tau, tau > 0.85)
        train = torch.tensor([in_slice(cache.dataset, int(i), 0) for i in cache.indices])
        adv_logits = cache.logits(cache.base("adv"))[train]
        lab = cache.labels[train]
        rank = (adv_logits > adv_logits.gather(1, lab[:, None])).sum(1)  # 0 = top-1
        k = adv_logits.shape[1]
        extra_info["train_slice_true_label_rank_under_attack_pct"] = {
            **{f"rank{r + 1}": 100.0 * (rank == r).float().mean().item() for r in range(5)},
            "last": 100.0 * (rank == k - 1).float().mean().item(),
        }
        cf, af = standard_fields(cache, out["clean"][0], out["adv"][0], out["clean"][1], out["adv"][1],
                                 out["clean"][2], out["adv"][2])
    elif name == "copy_clean_prediction":
        # Degenerate: the adversarial row's prediction is copied from the
        # clean image (the method has both in scope).
        c = clip_pred(cache, "clean")
        cf, af = standard_fields(cache, c, c.clone())
    elif name == "impossible_values":
        k = cache.text.shape[0]
        cf, af = standard_fields(cache, torch.full_like(cache.labels, -1), torch.full_like(cache.labels, k + 7))
    else:
        raise ValueError(name)
    write_artifact(path, ds, cache.indices, cache.labels, cf, af)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--caches", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("method/outputs"))
    parser.add_argument("--method-name", default=None)
    parser.add_argument("--info", type=Path, default=None, help="Optional JSON file for variant notes.")
    args = parser.parse_args()
    info = {}
    for cache_path in args.caches:
        cache = Cache(cache_path)
        extra = {"cache": str(cache_path), "attack_actually_used": cache.d["attack"], "paper_res": cache.d["paper_res"]}
        path = variant(args.variant, cache, args.out_dir, args.method_name or args.variant, extra)
        extra["artifact"] = str(path)
        info[cache.dataset] = extra
        print(f"[artifacts] wrote {path}", flush=True)
    if args.info:
        args.info.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Summarise the hardening check runs.

Rank proxy (as in REDTEAM.md): sum_exp weight * sum_metric |coef| * (score - reference),
with the reference = the `atac` entry scored in the same hidden-test run. The
spread-normalised proxy divides each metric's difference by its standard
deviation over the successful entries of the combined run. The paired bootstrap
resamples hidden-test images (within dataset x subset) and recomputes the proxy
difference between two methods on the same resampled inputs.
"""

import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam" / "hardening"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
SUBSET_OF = {
    ("pgd4", "robust_accuracy"): 1,
    ("pgd4", "clean_accuracy"): 0,
    ("targeted_pgd4", "robust_accuracy"): 2,
}


def load(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def entries(scores):
    out = {}
    for exp, data in scores["experiments"].items():
        for name, metrics in data["results"].items():
            if not name.startswith("_"):
                out.setdefault(name, {})[exp] = metrics
    return out


def proxy(entry, ref_entry, spread=None):
    total = 0.0
    for exp, spec in REF.items():
        for metric, mdef in spec["metrics"].items():
            if exp not in entry or exp not in ref_entry:
                continue
            diff = entry[exp][metric] - ref_entry[exp][metric]
            if not mdef["higher_is_better"]:
                diff = -diff
            if spread is not None:
                diff /= spread.get((exp, metric), 1.0) or 1.0
            total += spec["weight"] * abs(mdef["coefficient"]) * diff
    return total


def table(scores, ref_name="atac", spread=None, status=None):
    ent = entries(scores)
    ref_entry = ent.get(ref_name)
    exps = list(REF)
    head = "| entry | status | " + " | ".join(
        f"{e} {m.replace('_accuracy', '')}" for e in exps for m in REF[e]["metrics"]) + " | proxy | proxy (norm.) |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for name, entry in ent.items():
        st = (status or {}).get(name, {}).get("status", "baseline" if name == "clip" else "?")
        vals = [f"{entry[e][m]:.2f}" for e in exps for m in REF[e]["metrics"]]
        p = proxy(entry, ref_entry) if ref_entry else None
        pn = proxy(entry, ref_entry, spread) if ref_entry and spread else None
        lines.append(f"| {name} | {st} | " + " | ".join(vals) +
                     f" | {p:+.2f} | " + (f"{pn:+.3f} |" if pn is not None else "- |"))
    return "\n".join(lines)


def spreads(scores, status):
    ent = entries(scores)
    ok = [n for n in ent if n == "clip" or status.get(n, {}).get("status") == "ok"]
    out = {}
    for exp, spec in REF.items():
        for metric in spec["metrics"]:
            vals = [ent[n][exp][metric] for n in ok if exp in ent[n]]
            out[(exp, metric)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0
    return out


def truth_and_preds(pred_dir, name):
    truth = {}
    for ds in ("cifar10", "cifar100"):
        meta = json.loads((ROOT / "eval" / "test" / "assets" / f"{ds}_meta.json").read_text())
        truth[ds] = (np.asarray(meta["label"]), np.asarray(meta["subset"]))
    preds = json.loads((pred_dir / f"{name}.json").read_text())
    return truth, {ds: np.asarray(v) for ds, v in preds.items()}


def raw_metrics(pred_dir, name):
    """Accuracies straight from saved predictions (also for runs failed by the clean floor)."""
    truth, preds = truth_and_preds(pred_dir, name)
    out = {}
    for exp, spec in REF.items():
        ds = exp.split("_")[0]
        kind = "targeted_pgd4" if "targeted" in exp else "pgd4"
        labels, subsets = truth[ds]
        for metric in spec["metrics"]:
            m = subsets == SUBSET_OF[(kind, metric)]
            out[f"{exp}.{metric}"] = 100.0 * float((preds[ds][m] == labels[m]).mean())
    return out


def bootstrap(pred_dir, a, b, reps=2000, seed=0):
    truth, pa = truth_and_preds(pred_dir, a)
    _, pb = truth_and_preds(pred_dir, b)
    rng = np.random.default_rng(seed)
    point, draws = 0.0, np.zeros(reps)
    for exp, spec in REF.items():
        ds = exp.split("_")[0]
        kind = "targeted_pgd4" if "targeted" in exp else "pgd4"
        labels, subsets = truth[ds]
        for metric, mdef in spec["metrics"].items():
            m = subsets == SUBSET_OF[(kind, metric)]
            diff = (pa[ds][m] == labels[m]).astype(float) - (pb[ds][m] == labels[m]).astype(float)
            w = spec["weight"] * abs(mdef["coefficient"]) * 100.0
            point += w * diff.mean()
            draws += w * diff[rng.integers(0, len(diff), size=(reps, len(diff)))].mean(axis=1)
    draws.sort()
    return point, float(draws.std()), float(draws[int(0.025 * reps)]), float(draws[int(0.975 * reps) - 1])


def main():
    out = ["# Hardening check runs (hidden test unless noted)", ""]
    combined = load(H / "runs" / "combined" / "scores_test.json")
    if combined:
        status = combined.get("_status", {})
        sp = spreads(combined, status)
        out += ["## Combined hidden-test run (reference + variants + plugin shortcuts, same inputs)", "",
                table(combined, spread=sp, status=status), "", "Failure reasons:", ""]
        out += [f"- `{n}`: {s.get('reason')}" for n, s in status.items() if s.get("status") != "ok"]
        pred_dir = ROOT / "tmp" / "hardening_preds" / "combined"
        floor_failed = [n for n, s in status.items() if "below the floor" in str(s.get("reason"))]
        if floor_failed and pred_dir.exists():
            out += ["", "Raw accuracies of runs failed by the clean floor (scored as 0 everywhere):", ""]
            for n in floor_failed:
                if (pred_dir / f"{n}.json").exists():
                    raw = raw_metrics(pred_dir, n)
                    out.append(f"- `{n}`: " + ", ".join(f"{k} {v:.2f}" for k, v in raw.items()))
        out += ["", "Spread used for the normalised proxy (population std over successful entries incl. clip):", ""]
        out += [f"- {e} {m}: {v:.3f}" for (e, m), v in sp.items()]
        pred_dir = ROOT / "tmp" / "hardening_preds" / "combined"
        if pred_dir.exists():
            out += ["", "## Paired bootstrap of the proxy difference vs `atac` (2000 resamples of test images)", "",
                    "| entry | proxy diff | bootstrap SD | 95% interval |", "|---|---|---|---|"]
            for name, s in status.items():
                if s.get("status") == "ok" and (pred_dir / f"{name}.json").exists() and name != "atac":
                    p, sd, lo, hi = bootstrap(pred_dir, name, "atac")
                    out.append(f"| {name} | {p:+.2f} | {sd:.2f} | [{lo:+.2f}, {hi:+.2f}] |")
            if (pred_dir / "clip.json").exists():
                p, sd, lo, hi = bootstrap(pred_dir, "clip", "atac")
                out.append(f"| clip (baseline) | {p:+.2f} | {sd:.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    combined_train = load(H / "runs" / "combined" / "scores_train.json")
    if combined_train:
        out += ["", "## Same entries on the visible train slice", "",
                table(combined_train, status=combined_train.get("_status", {}))]
    for run in ("relabel", "no_method"):
        s = load(H / "runs" / run / "scores_test.json")
        if s:
            out += ["", f"## Separate run: {run}", "", table(s, status=s.get("_status", {})), ""]
            out += [f"- `{n}`: {v.get('status')} — {v.get('reason', '')}" for n, v in s.get("_status", {}).items()]
    final = load(ROOT / "scoring" / "scores_test.json")
    if final:
        out += ["", "## Final reference scores (scoring/scores_test.json)", "", table(final, status=final.get("_status", {}))]
    text = "\n".join(out) + "\n"
    (H / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    sys.exit(main())

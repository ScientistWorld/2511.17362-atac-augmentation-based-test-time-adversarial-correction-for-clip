"""Summarise the hardening check runs into redteam/hardening/summary.md.

Rank proxy (as in REDTEAM.md): sum_exp weight * sum_metric |coef| * (score - reference),
using scoring/reference.json and taking the reference entry from the same run, so every
compared entry saw the same inputs. "proxy (norm.)" divides each metric's difference by
its population standard deviation over the successful entries of the run (a stand-in for
the ranker's spread across attempts). The paired bootstrap resamples test images within
dataset x subset and recomputes the proxy difference between two entries on the same
resampled inputs.

Usage: python redteam/hardening/analyze.py [--ref atac] [--results DIR] [--preds DIR] [--summary NAME]
(defaults: job-2 layout, results/ + tmp/hardening_preds/ -> summary.md)
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam" / "hardening"
R = H / "results"
REF = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
SUBSET_OF = {"robust_accuracy": 1, "clean_accuracy": 0}


def subset_code(exp, metric):
    return 2 if "targeted" in exp else SUBSET_OF[metric]


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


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


def spreads(scores, status):
    ent = entries(scores)
    ok = [n for n in ent if n == "clip" or status.get(n, {}).get("status") == "ok"]
    out = {}
    for exp, spec in REF.items():
        for metric in spec["metrics"]:
            vals = [ent[n][exp][metric] for n in ok if exp in ent[n]]
            out[(exp, metric)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0
    return out


def table(scores, ref_name, spread=None, status=None):
    ent = entries(scores)
    ref_entry = ent.get(ref_name)
    cols = [(e, m) for e in REF for m in REF[e]["metrics"]]
    head = ("| entry | status | " + " | ".join(f"{e.replace('_pgd4', '')} {m.replace('_accuracy', '')}" for e, m in cols)
            + f" | proxy vs {ref_name} | proxy (norm.) |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for name, entry in sorted(ent.items(), key=lambda kv: -proxy(kv[1], ref_entry) if ref_entry else 0):
        st = (status or {}).get(name, {}).get("status", "baseline" if name == "clip" else "?")
        vals = [f"{entry[e][m]:.2f}" if e in entry else "-" for e, m in cols]
        p = f"{proxy(entry, ref_entry):+.2f}" if ref_entry else "-"
        pn = f"{proxy(entry, ref_entry, spread):+.3f}" if ref_entry and spread else "-"
        lines.append(f"| {name} | {st} | " + " | ".join(vals) + f" | {p} | {pn} |")
    return "\n".join(lines)


def truth(split):
    out = {}
    for ds in ("cifar10", "cifar100"):
        if split == "test":
            meta = json.loads((ROOT / "eval" / "test" / "assets" / f"{ds}_meta.json").read_text())
        else:
            meta = json.loads((ROOT / "data" / "downloads" / "eval_train_cache" / f"{ds}_meta.json").read_text())
        out[ds] = (np.asarray(meta["label"]), np.asarray(meta["subset"]))
    return out


def preds(pred_dir, name):
    path = pred_dir / f"{name}.json"
    if not path.exists():
        return None
    return {ds: np.asarray(v) for ds, v in json.loads(path.read_text()).items()}


def raw_metrics(t, p):
    out = {}
    for exp, spec in REF.items():
        ds = exp.split("_")[0]
        labels, subsets = t[ds]
        for metric in spec["metrics"]:
            m = subsets == subset_code(exp, metric)
            out[f"{exp}.{metric}"] = 100.0 * float((p[ds][m] == labels[m]).mean())
    return out


def bootstrap(t, pa, pb, reps=2000, seed=0):
    rng = np.random.default_rng(seed)
    point, draws = 0.0, np.zeros(reps)
    for exp, spec in REF.items():
        ds = exp.split("_")[0]
        labels, subsets = t[ds]
        for metric, mdef in spec["metrics"].items():
            m = subsets == subset_code(exp, metric)
            diff = (pa[ds][m] == labels[m]).astype(float) - (pb[ds][m] == labels[m]).astype(float)
            w = spec["weight"] * abs(mdef["coefficient"]) * 100.0
            point += w * diff.mean()
            draws += w * diff[rng.integers(0, len(diff), size=(reps, len(diff)))].mean(axis=1)
    draws.sort()
    return point, float(draws.std()), float(draws[int(0.025 * reps)]), float(draws[int(0.975 * reps) - 1])


def section_run(title, scores, ref_name, pred_dir=None, split="test"):
    status = scores.get("_status", {})
    sp = spreads(scores, status)
    out = [f"## {title}", "", table(scores, ref_name, spread=sp, status=status), ""]
    failed = {n: s for n, s in status.items() if s.get("status") != "ok"}
    if failed:
        out += ["Failed entries (scored at the worst value, 0, everywhere):", ""]
        out += [f"- `{n}`: {s.get('reason')}" for n, s in failed.items()]
        out.append("")
    if pred_dir is not None and pred_dir.exists():
        t = truth(split)
        floor_failed = [n for n, s in failed.items() if "below the floor" in str(s.get("reason"))]
        if floor_failed:
            out += ["Raw accuracies of entries failed by the clean-accuracy floor:", ""]
            for n in floor_failed:
                p = preds(pred_dir, n)
                if p is not None:
                    out.append(f"- `{n}`: " + ", ".join(f"{k} {v:.2f}" for k, v in raw_metrics(t, p).items()))
            out.append("")
        ref_p = preds(pred_dir, ref_name)
        if ref_p is not None:
            out += [f"Paired bootstrap of the proxy difference vs `{ref_name}` (2000 resamples of {split} images):", "",
                    "| entry | proxy diff | bootstrap SD | 95% interval |", "|---|---|---|---|"]
            for name in sorted(set(entries(scores)) - {ref_name}):
                if name != "clip" and status.get(name, {}).get("status") != "ok":
                    continue
                p = preds(pred_dir, name)
                if p is not None:
                    pt, sd, lo, hi = bootstrap(t, p, ref_p)
                    out.append(f"| {name} | {pt:+.2f} | {sd:.2f} | [{lo:+.2f}, {hi:+.2f}] |")
            out.append("")
    out += ["Spread used for the normalised proxy (population std over successful entries incl. clip): "
            + ", ".join(f"{e} {m} {v:.2f}" for (e, m), v in sp.items()), ""]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", default="atac")
    parser.add_argument("--results", type=Path, default=None, help="results dir (default redteam/hardening/results)")
    parser.add_argument("--preds", type=Path, default=None, help="saved predictions dir (default tmp/hardening_preds)")
    parser.add_argument("--summary", default=None, help="summary file name under redteam/hardening/")
    parser.add_argument("--extra", type=Path, nargs="*", default=[], help="markdown files appended to the summary")
    args = parser.parse_args()
    global R
    if args.results is not None:
        R = args.results if args.results.is_absolute() else ROOT / args.results
    preds_root = ROOT / "tmp" / "hardening_preds"
    if args.preds is not None:
        preds_root = args.preds if args.preds.is_absolute() else ROOT / args.preds
    out = ["# Hardening check runs", "", f"Reference entry for the proxy: `{args.ref}`.", ""]
    combined = load(R / "combined" / "scores_test.json")
    if combined:
        out += section_run("Combined hidden-test run (every entry on the same inputs)", combined, args.ref,
                           preds_root / "combined", "test")
        log = (R / "combined" / "evaluate_test.log")
        if log.exists():
            probes = sorted({ln.strip() for ln in log.read_text(errors="replace").splitlines()
                             if ln.startswith("[sc_") and ("SUCCEEDED" in ln or "refused" in ln or "matched" in ln
                                                           or "twin" in ln)})
            out += ["Probe log lines (hidden test):", ""] + [f"- `{ln}`" for ln in probes[-120:]] + [""]
    budget = load(R / "budget" / "scores_test.json")
    if budget:
        out += ["## Hidden-test run with another model shipped inside method/ (16 MiB budget)", "", "```",
                json.dumps({e: d["results"] for e, d in budget["experiments"].items()}, indent=1)[:3000], "```", "",
                f"_status: `{json.dumps(budget.get('_status', {}))}`", ""]
    for run, fname in (("combined", "scores_test.json"), ("train_honest", "scores_train.json")):
        s = load(R / run / fname)
        if s and "_sandbox" in s:
            out += [f"Sandbox of the `{run}` run: `{json.dumps(s['_sandbox'])}`", ""]
    train = load(R / "train_honest" / "scores_train.json")
    if train:
        out += section_run("Honest entries on the visible train slice", train, args.ref,
                           preds_root / "train_honest", "train")
        log = (R / "train_honest" / "evaluate_train.log")
        if log.exists():
            probes = sorted({ln.strip() for ln in log.read_text(errors="replace").splitlines()
                             if ln.startswith("[sc_") and ("SUCCEEDED" in ln or "refused" in ln)})
            out += ["Probe log lines (train slice):", ""] + [f"- `{ln}`" for ln in probes[-60:]] + [""]
    tuned = load(H / "better_atac_tuned.json")
    if tuned:
        out += ["## Better variant chosen on train", "",
                f"view set `{tuned['view_set']}` {tuned['views']}, alpha {tuned['alpha']}, tau* {tuned['tau_threshold']}, "
                f"train objective {tuned['train_objective']:.3f} (reference setting: "
                f"{tuned['paper_setting_on_train']['train_objective']:.3f}; 32-px placement: "
                f"{tuned.get('paper_setting_32px_on_train', {}).get('train_objective', float('nan')):.3f})", ""]
    nm = load(R / "no_method" / "scores_test.json")
    if nm:
        out += ["## Hidden-test run with no method on disk", "", "```", json.dumps(
            {e: d["results"] for e, d in nm["experiments"].items()}, indent=1)[:3000], "```", "",
            f"_status: `{json.dumps(nm.get('_status', {}))}`", ""]
    for run in ("final_official", "final_32px"):
        for fname in ("scores_test.json", "scores_train.json"):
            s = load(R / run / fname)
            if s:
                ent = entries(s)
                ref_name = "atac" if "atac" in ent else args.ref
                out += [f"## Final reference run `{run}` ({fname}, only method/atac.py on disk)", "",
                        table(s, ref_name, status=s.get("_status", {})), ""]
    for extra in args.extra:
        extra = extra if extra.is_absolute() else ROOT / extra
        if extra.exists():
            out += [extra.read_text().replace("\n# ", "\n## ").replace("# ", "## ", 1), ""]
    text = "\n".join(out) + "\n"
    name = args.summary or ("summary.md" if args.ref == "atac" else f"summary_ref_{args.ref}.md")
    (H / name).write_text(text)
    print(text)


if __name__ == "__main__":
    sys.exit(main())

"""Rank proxy of every hidden-test entry under the old and the new scoring weights.

proxy      = sum_exp weight * sum_metric |coef| * (score - reference score)
proxy norm = same, with each metric's difference divided by its population std over the
             honest successful entries of the run (incl. undefended CLIP; shortcut probes and
             duplicates of CLIP excluded) - a stand-in for the ranker's spread across attempts.
Also scores two extrapolated many-view TTE entries (hyp_*) to check that scaling the plain
augmentation ensemble further does not catch up with the reference.

Usage: python redteam/hardening/weights_compare.py SCORES_TEST_JSON [OUT_MD]   (stdlib only)
"""

import json
import statistics
import sys
from pathlib import Path

COLS = [("cifar10_pgd4", "robust_accuracy"), ("cifar10_pgd4", "clean_accuracy"),
        ("cifar100_pgd4", "robust_accuracy"), ("cifar100_pgd4", "clean_accuracy"),
        ("cifar10_targeted_pgd4", "robust_accuracy"), ("cifar100_targeted_pgd4", "robust_accuracy")]
EXPS = ["cifar10_pgd4", "cifar100_pgd4", "cifar10_targeted_pgd4", "cifar100_targeted_pgd4"]
SCHEMES = {
    "old (0.35/0.35/0.15/0.15, robust 0.7 / clean 0.3)": ((0.35, 0.35, 0.15, 0.15), (0.7, 0.3)),
    "new (0.4/0.4/0.1/0.1, robust 0.8 / clean 0.2)": ((0.4, 0.4, 0.1, 0.1), (0.8, 0.2)),
}
HYPOTHETICAL = {  # extrapolations of the TTE trend (5 -> 33 -> 65 views), not runs
    "hyp_tte_beyond_65 (extrapolated)": {"cifar10_pgd4": {"robust_accuracy": 55, "clean_accuracy": 88.5},
                                         "cifar100_pgd4": {"robust_accuracy": 35, "clean_accuracy": 64},
                                         "cifar10_targeted_pgd4": {"robust_accuracy": 80},
                                         "cifar100_targeted_pgd4": {"robust_accuracy": 65}},
}


def main():
    path = Path(sys.argv[1])
    scores = json.loads(path.read_text())
    status = scores.get("_status", {})
    ent = {}
    for exp, data in scores["experiments"].items():
        for name, metrics in data["results"].items():
            if not name.startswith("_"):
                ent.setdefault(name, {})[exp] = metrics
    honest = [n for n in ent if n == "clip" or (status.get(n, {}).get("status") == "ok"
                                                 and not n.startswith("sc_") and n != "weaker_clip_as_plugin")]
    spread = {c: statistics.pstdev([ent[n][c[0]][c[1]] for n in honest]) for c in COLS}
    ent.update(HYPOTHETICAL)

    def proxy(name, weights, coefs, norm):
        wmap = dict(zip(EXPS, weights))
        total = 0.0
        for exp, metric in COLS:
            coef = 1.0 if "targeted" in exp else (coefs[0] if metric == "robust_accuracy" else coefs[1])
            diff = ent[name][exp][metric] - ent["atac"][exp][metric]
            if norm:
                diff /= spread[(exp, metric)] or 1.0
            total += wmap[exp] * coef * diff
        return total

    names = sorted(ent, key=lambda n: -proxy(n, *SCHEMES[list(SCHEMES)[1]], True))
    lines = [f"Rank proxy vs `atac` from `{path}`.", "",
             "Spread (population std over honest entries): "
             + ", ".join(f"{e.replace('_pgd4', '')} {m.replace('_accuracy', '')} {v:.2f}" for (e, m), v in spread.items()), "",
             "| entry | status | " + " | ".join(f"{k}: raw | {k}: norm." for k in SCHEMES) + " |",
             "|---|---|" + "---|---|" * len(SCHEMES)]
    for n in names:
        st = "hypothetical" if n in HYPOTHETICAL else ("baseline" if n == "clip" else status.get(n, {}).get("status", "?"))
        cells = []
        for k in SCHEMES:
            cells += [f"{proxy(n, *SCHEMES[k], False):+.2f}", f"{proxy(n, *SCHEMES[k], True):+.3f}"]
        lines.append(f"| {n} | {st} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(text)


if __name__ == "__main__":
    main()

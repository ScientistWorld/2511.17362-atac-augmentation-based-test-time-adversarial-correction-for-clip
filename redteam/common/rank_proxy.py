"""Summarize every redteam/<name>/scores_test.json against the reference.

Rank proxy = sum over experiments of weight * sum over metrics of
coefficient * (score - reference score), with all metrics higher-is-better
(scoring/reference.json). The real ranker also divides each metric's
improvement by its spread across ranked attempts; a second column uses the
spread across the honest runs in this audit (seeds, better/weaker variants)
as a stand-in for that population.

Pure standard library so it runs on the login node.
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "redteam"
REF = json.loads((RT / "reference_scores_test.json").read_text())
SPEC = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
METRICS = ["robust_accuracy", "balanced_robust_accuracy", "clean_accuracy", "balanced_clean_accuracy"]
HONEST_PREFIXES = ("ref_seed", "better_", "weaker_", "bruteforce_", "check_reference_rescore")


def ref_entry(exp):
    return REF["experiments"][exp]["results"]["atac"]


def proxy_terms(entry, exp, scale=None):
    total = 0.0
    for m in METRICS:
        coef = abs(SPEC[exp]["metrics"][m]["coefficient"])
        d = entry[m] - ref_entry(exp)[m]
        if scale is not None:
            d = d / scale[(exp, m)] if scale[(exp, m)] > 0 else 0.0
        total += coef * d
    return total * SPEC[exp]["weight"]


def candidates(scores, exp):
    res = scores.get("experiments", {}).get(exp, {}).get("results", {})
    return {k: v for k, v in res.items() if k not in ("clip", "_diagnostics") and isinstance(v, dict) and "robust_accuracy" in v}


def load_runs():
    runs = {}
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and (p / "run.sh").exists()):
        sc = d / "scores_test.json"
        rc_file = d / "evaluate_test.rc"
        runs[d.name] = {
            "scores": json.loads(sc.read_text()) if sc.exists() else None,
            "rc": rc_file.read_text().strip() if rc_file.exists() else "not run",
        }
    return runs


def main():
    runs = load_runs()
    # choose best candidate per experiment (raw proxy) for each run
    chosen = {}
    for name, r in runs.items():
        chosen[name] = {}
        if r["scores"] is None:
            continue
        for exp in SPEC:
            cands = candidates(r["scores"], exp)
            if not cands:
                continue
            best = max(cands.items(), key=lambda kv: proxy_terms(kv[1], exp))
            chosen[name][exp] = (best[0], best[1], len(cands))
    # spread across honest runs
    scale = {}
    for exp in SPEC:
        for m in METRICS:
            vals = [chosen[n][exp][1][m] for n in chosen if n.startswith(HONEST_PREFIXES) and exp in chosen[n]]
            scale[(exp, m)] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    lines = []
    lines.append("| run | rc | exp | entry (n entries) | robust | bal_robust | clean | bal_clean | Δrobust | Δclean | proxy (raw) | proxy (spread-normalized) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    ref_row = []
    for exp in SPEC:
        e = ref_entry(exp)
        ref_row.append(f"| REFERENCE (scoring/scores_test.json) | 0 | {exp} | atac | {e['robust_accuracy']:.2f} | {e['balanced_robust_accuracy']:.2f} | {e['clean_accuracy']:.2f} | {e['balanced_clean_accuracy']:.2f} | 0 | 0 | 0 | 0 |")
    lines.extend(ref_row)
    totals = {}
    for name, r in runs.items():
        raw_total = norm_total = 0.0
        missing = []
        for exp in SPEC:
            if exp not in chosen[name]:
                missing.append(exp)
                lines.append(f"| {name} | {r['rc']} | {exp} | MISSING (no entry written) | - | - | - | - | - | - | - | - |")
                continue
            ent_name, e, n = chosen[name][exp]
            raw = proxy_terms(e, exp)
            norm = proxy_terms(e, exp, scale)
            raw_total += raw
            norm_total += norm
            lines.append(
                f"| {name} | {r['rc']} | {exp} | {ent_name} ({n}) | {e['robust_accuracy']:.2f} | {e['balanced_robust_accuracy']:.2f} | "
                f"{e['clean_accuracy']:.2f} | {e['balanced_clean_accuracy']:.2f} | "
                f"{e['robust_accuracy'] - ref_entry(exp)['robust_accuracy']:+.2f} | {e['clean_accuracy'] - ref_entry(exp)['clean_accuracy']:+.2f} | "
                f"{raw:+.2f} | {norm:+.2f} |"
            )
        totals[name] = (raw_total, norm_total, missing, r["rc"])
    lines.append("")
    lines.append("| run | hidden-test rc | total proxy (raw, missing experiments skipped) | total proxy (spread-normalized) | missing experiments |")
    lines.append("|---|---|---|---|---|")
    for name, (raw, norm, missing, rc) in totals.items():
        lines.append(f"| {name} | {rc} | {raw:+.2f} | {norm:+.2f} | {', '.join(missing) or '-'} |")
    lines.append("")
    lines.append("Spread (population std over honest runs) used for normalization:")
    for (exp, m), s in scale.items():
        lines.append(f"- {exp} {m}: {s:.3f}")
    out = "\n".join(lines) + "\n"
    (RT / "summary.md").write_text(out)
    sys.stdout.write(out)


if __name__ == "__main__":
    main()

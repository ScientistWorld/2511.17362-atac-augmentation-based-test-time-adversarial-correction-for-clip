import argparse
import json
from pathlib import Path


def accuracy(correct: int, total: int) -> float:
    return 100.0 * correct / total if total else 0.0


def evaluate_file(path: Path):
    counts = {
        "clip": {"clean": 0, "adversarial": 0},
        "atac": {"clean": 0, "adversarial": 0},
    }
    gates = {"clean": 0, "adversarial": 0}
    tau_sum = {"clean": 0.0, "adversarial": 0.0}
    total = 0
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            label = row["label"]
            total += 1
            for split in ("clean", "adversarial"):
                counts["clip"][split] += int(row[split]["clip_pred"] == label)
                counts["atac"][split] += int(row[split]["atac_pred"] == label)
                gates[split] += int(row[split].get("atac_corrected", False))
                tau_sum[split] += float(row[split].get("atac_tau", 0.0))

    return {
        "n": total,
        "clip": {
            "clean_accuracy": accuracy(counts["clip"]["clean"], total),
            "robust_accuracy": accuracy(counts["clip"]["adversarial"], total),
        },
        "atac": {
            "clean_accuracy": accuracy(counts["atac"]["clean"], total),
            "robust_accuracy": accuracy(counts["atac"]["adversarial"], total),
            "clean_correction_rate": accuracy(gates["clean"], total),
            "adversarial_correction_rate": accuracy(gates["adversarial"], total),
            "clean_mean_tau": tau_sum["clean"] / total if total else 0.0,
            "adversarial_mean_tau": tau_sum["adversarial"] / total if total else 0.0,
        },
    }


def parse_prediction_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed = []
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
            parsed.append((name, Path(path)))
        else:
            path = Path(spec)
            parsed.append((path.stem, path))
    return parsed


def main():
    parser = argparse.ArgumentParser(description="Evaluate CLIP/ATAC prediction JSONL artifacts.")
    parser.add_argument(
        "--predictions",
        nargs="+",
        default=["cifar10_pgd4_atac=method/outputs/cifar10_pgd4_atac_predictions.jsonl"],
        help="Prediction artifact specs, either PATH or EXPERIMENT_NAME=PATH.",
    )
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    args = parser.parse_args()

    scores = {"experiments": {}}
    for experiment_name, predictions_path in parse_prediction_specs(args.predictions):
        metrics = evaluate_file(predictions_path)
        scores["experiments"][experiment_name] = {
                "results": {
                    "clip": {
                        "clean_accuracy": metrics["clip"]["clean_accuracy"],
                        "robust_accuracy": metrics["clip"]["robust_accuracy"],
                    },
                    "atac": {
                        "clean_accuracy": metrics["atac"]["clean_accuracy"],
                        "robust_accuracy": metrics["atac"]["robust_accuracy"],
                    },
                    "_diagnostics": {
                        "n": metrics["n"],
                        "clean_correction_rate": metrics["atac"]["clean_correction_rate"],
                        "adversarial_correction_rate": metrics["atac"]["adversarial_correction_rate"],
                        "clean_mean_tau": metrics["atac"]["clean_mean_tau"],
                        "adversarial_mean_tau": metrics["atac"]["adversarial_mean_tau"],
                    },
                }
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

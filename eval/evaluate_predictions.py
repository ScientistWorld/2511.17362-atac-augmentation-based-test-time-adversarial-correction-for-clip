import argparse
import json
from pathlib import Path


def accuracy(correct: int, total: int) -> float:
    return 100.0 * correct / total if total else 0.0


def read_prediction(row: dict, split: str, preferred_field: str, fallback_field: str) -> int:
    split_row = row[split]
    if preferred_field in split_row:
        return split_row[preferred_field]
    return split_row[fallback_field]


def evaluate_file(path: Path, baseline_field: str, method_field: str):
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
                baseline_pred = read_prediction(row, split, baseline_field, "clip_pred")
                method_pred = read_prediction(row, split, method_field, "atac_pred")
                counts["clip"][split] += int(baseline_pred == label)
                counts["atac"][split] += int(method_pred == label)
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
    parser.add_argument("--baseline-name", default="clip")
    parser.add_argument("--method-name", default="atac")
    parser.add_argument("--baseline-field", default="baseline_pred")
    parser.add_argument("--method-field", default="method_pred")
    args = parser.parse_args()

    scores = {"experiments": {}}
    for experiment_name, predictions_path in parse_prediction_specs(args.predictions):
        metrics = evaluate_file(predictions_path, args.baseline_field, args.method_field)
        scores["experiments"][experiment_name] = {
                "results": {
                    args.baseline_name: {
                        "clean_accuracy": metrics["clip"]["clean_accuracy"],
                        "robust_accuracy": metrics["clip"]["robust_accuracy"],
                    },
                    args.method_name: {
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

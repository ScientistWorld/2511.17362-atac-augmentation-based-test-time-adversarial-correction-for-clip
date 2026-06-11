import argparse
import json
import math
from pathlib import Path

from data.cifar10 import CIFAR10Test
from data.cifar100 import CIFAR100Test


DATASET_SPECS = {
    "cifar10": {
        "root": Path("data/downloads/cifar-10"),
        "loader": CIFAR10Test,
    },
    "cifar100": {
        "root": Path("data/downloads/cifar-100"),
        "loader": CIFAR100Test,
    },
}


def expected_dataset_for_experiment(experiment_name: str) -> str | None:
    if experiment_name.startswith("cifar100"):
        return "cifar100"
    if experiment_name.startswith("cifar10"):
        return "cifar10"
    return None


def dataset_labels(dataset_name: str, cache: dict[str, list[int]]) -> list[int]:
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset in prediction artifact: {dataset_name}")
    if dataset_name not in cache:
        spec = DATASET_SPECS[dataset_name]
        dataset = spec["loader"](spec["root"])
        cache[dataset_name] = [int(label) for label in dataset.labels]
    return cache[dataset_name]


def verify_attack_metadata(row: dict, expected: dict | None) -> None:
    if expected is None:
        return
    attack = row.get("attack")
    if attack is None:
        raise ValueError("Prediction row is missing required attack metadata")
    if attack.get("type") != expected["type"]:
        raise ValueError(f"Unexpected attack type: {attack.get('type')}")
    for key in ("epsilon", "step_size"):
        if not math.isclose(float(attack.get(key)), float(expected[key]), rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"Unexpected attack {key}: {attack.get(key)}")
    for key in ("steps", "random_start"):
        if attack.get(key) != expected[key]:
            raise ValueError(f"Unexpected attack {key}: {attack.get(key)}")


def accuracy(correct: int, total: int) -> float:
    return 100.0 * correct / total if total else 0.0


def read_prediction(row: dict, split: str, preferred_field: str, fallback_field: str) -> int:
    split_row = row[split]
    if preferred_field in split_row:
        return split_row[preferred_field]
    return split_row[fallback_field]


def evaluate_file(
    experiment_name: str,
    path: Path,
    baseline_field: str,
    method_field: str,
    label_cache: dict[str, list[int]],
    expected_attack: dict | None,
):
    counts = {
        "clip": {"clean": 0, "adversarial": 0},
        "atac": {"clean": 0, "adversarial": 0},
    }
    gates = {"clean": 0, "adversarial": 0}
    tau_sum = {"clean": 0.0, "adversarial": 0.0}
    expected_dataset = expected_dataset_for_experiment(experiment_name)
    seen_indices = set()
    total = 0
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            dataset_name = row.get("dataset")
            if expected_dataset is not None and dataset_name != expected_dataset:
                raise ValueError(
                    f"{path} row has dataset {dataset_name}, expected {expected_dataset} "
                    f"for experiment {experiment_name}"
                )
            labels = dataset_labels(dataset_name, label_cache)
            index = int(row["index"])
            if index < 0 or index >= len(labels):
                raise ValueError(f"{path} row index {index} is outside {dataset_name} test split")
            if (dataset_name, index) in seen_indices:
                raise ValueError(f"{path} contains duplicate row for {dataset_name} index {index}")
            seen_indices.add((dataset_name, index))
            label = int(row["label"])
            if label != labels[index]:
                raise ValueError(
                    f"{path} row label mismatch for {dataset_name} index {index}: "
                    f"artifact={label}, dataset={labels[index]}"
                )
            verify_attack_metadata(row, expected_attack)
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
        default=[
            "cifar10_pgd4_atac=method/outputs/cifar10_pgd4_atac_predictions.jsonl",
            "cifar100_pgd4_atac=method/outputs/cifar100_pgd4_atac_predictions.jsonl",
        ],
        help="Prediction artifact specs, either PATH or EXPERIMENT_NAME=PATH.",
    )
    parser.add_argument("--output", type=Path, default=Path("scoring/scores.json"))
    parser.add_argument("--baseline-name", default="clip")
    parser.add_argument("--method-name", default="atac")
    parser.add_argument("--baseline-field", default="baseline_pred")
    parser.add_argument("--method-field", default="method_pred")
    parser.add_argument("--require-pgd4-metadata", action="store_true")
    parser.add_argument(
        "--omit-baseline-for",
        nargs="*",
        default=[],
        help=(
            "Experiment names where the baseline should remain a diagnostic in the "
            "prediction artifact but be omitted from scoring output."
        ),
    )
    args = parser.parse_args()

    expected_attack = None
    if args.require_pgd4_metadata:
        expected_attack = {
            "type": "pgd_linf",
            "epsilon": 4 / 255,
            "step_size": 1 / 255,
            "steps": 10,
            "random_start": True,
        }

    scores = {"experiments": {}}
    label_cache = {}
    omit_baseline_for = set(args.omit_baseline_for)
    for experiment_name, predictions_path in parse_prediction_specs(args.predictions):
        metrics = evaluate_file(
            experiment_name,
            predictions_path,
            args.baseline_field,
            args.method_field,
            label_cache,
            expected_attack,
        )
        results = {}
        if experiment_name not in omit_baseline_for:
            results[args.baseline_name] = {
                "clean_accuracy": metrics["clip"]["clean_accuracy"],
                "robust_accuracy": metrics["clip"]["robust_accuracy"],
            }
        results[args.method_name] = {
            "clean_accuracy": metrics["atac"]["clean_accuracy"],
            "robust_accuracy": metrics["atac"]["robust_accuracy"],
        }
        results["_diagnostics"] = {
            "n": metrics["n"],
            "clean_correction_rate": metrics["atac"]["clean_correction_rate"],
            "adversarial_correction_rate": metrics["atac"]["adversarial_correction_rate"],
            "clean_mean_tau": metrics["atac"]["clean_mean_tau"],
            "adversarial_mean_tau": metrics["atac"]["adversarial_mean_tau"],
        }
        scores["experiments"][experiment_name] = {
            "results": results
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

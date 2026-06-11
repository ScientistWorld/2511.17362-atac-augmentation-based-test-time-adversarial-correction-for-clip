import argparse
import json
import math
import pickle
from pathlib import Path


DATASET_SPECS = {
    "cifar10": {
        "root": Path("data/downloads/cifar-10"),
        "labels_file": "test_batch",
        "labels_key": "labels",
    },
    "cifar100": {
        "root": Path("data/downloads/cifar-100"),
        "labels_file": "test",
        "labels_key": "fine_labels",
    },
}


def expected_dataset_for_experiment(experiment_name: str) -> str | None:
    if experiment_name.startswith("cifar100"):
        return "cifar100"
    if experiment_name.startswith("cifar10"):
        return "cifar10"
    return None


def dataset_labels(dataset_name: str, cache: dict[str, list[int] | None]) -> list[int] | None:
    if dataset_name not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset in prediction artifact: {dataset_name}")
    if dataset_name not in cache:
        spec = DATASET_SPECS[dataset_name]
        labels_path = spec["root"] / spec["labels_file"]
        if not labels_path.exists():
            raise FileNotFoundError(f"Missing {dataset_name} labels at {labels_path}")
        try:
            with labels_path.open("rb") as handle:
                batch = pickle.load(handle, encoding="latin1")
            cache[dataset_name] = [int(label) for label in batch[spec["labels_key"]]]
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            # The CIFAR python archives pickle image arrays as numpy objects.
            # In the packaged container numpy is installed and this strict
            # check runs. On a bare login-node Python, keep evaluation usable
            # by falling back to artifact labels plus duplicate-index checks.
            cache[dataset_name] = None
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


def optional_value(row: dict, primary: str, fallback: str, default):
    if primary in row:
        return row[primary]
    return row.get(fallback, default)


def infer_method_name(experiment_name: str, path: Path) -> str:
    stem = path.stem
    if stem.endswith("_predictions"):
        stem = stem[: -len("_predictions")]
    expected_dataset = expected_dataset_for_experiment(experiment_name)
    if expected_dataset and stem.startswith(f"{expected_dataset}_pgd4_"):
        return stem[len(f"{expected_dataset}_pgd4_") :]
    parts = experiment_name.split("_")
    return parts[-1] if parts else stem


def prediction_fields(row: dict, artifact_method_name: str, include_baseline: bool) -> dict[str, str]:
    clean = row["clean"]
    adversarial = row["adversarial"]
    fields = {}
    if include_baseline:
        if "baseline_pred" in clean and "baseline_pred" in adversarial:
            fields["clip"] = "baseline_pred"
        elif "clip_pred" in clean and "clip_pred" in adversarial:
            fields["clip"] = "clip_pred"
    if "method_pred" in clean and "method_pred" in adversarial:
        fields[artifact_method_name] = "method_pred"
    elif "atac_pred" in clean and "atac_pred" in adversarial:
        fields[artifact_method_name] = "atac_pred"
    reserved = {"baseline_pred", "clip_pred", "method_pred", "atac_pred"}
    for field in sorted(set(clean) & set(adversarial)):
        if field.endswith("_pred") and field not in reserved:
            fields[field[: -len("_pred")]] = field
    if not fields:
        raise ValueError("Prediction row does not contain any recognized *_pred fields")
    return fields


def evaluate_file(
    experiment_name: str,
    path: Path,
    artifact_method_name: str,
    label_cache: dict[str, list[int] | None],
    expected_attack: dict | None,
    include_baseline: bool,
):
    counts: dict[str, dict[str, int]] = {}
    class_counts = {}
    class_correct: dict[str, dict[str, dict[int, int]]] = {}
    gates = {"clean": 0, "adversarial": 0}
    tau_sum = {"clean": 0.0, "adversarial": 0.0}
    expected_dataset = expected_dataset_for_experiment(experiment_name)
    seen_indices = set()
    selected_fields: dict[str, str] | None = None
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
            if index < 0:
                raise ValueError(f"{path} row index {index} is negative")
            if labels is not None and index >= len(labels):
                raise ValueError(f"{path} row index {index} is outside {dataset_name} test split")
            if (dataset_name, index) in seen_indices:
                raise ValueError(f"{path} contains duplicate row for {dataset_name} index {index}")
            seen_indices.add((dataset_name, index))
            label = int(row["label"])
            if labels is not None and label != labels[index]:
                raise ValueError(
                    f"{path} row label mismatch for {dataset_name} index {index}: "
                    f"artifact={label}, dataset={labels[index]}"
                )
            verify_attack_metadata(row, expected_attack)
            fields = prediction_fields(row, artifact_method_name, include_baseline)
            if selected_fields is None:
                selected_fields = fields
                for method_name in selected_fields:
                    counts[method_name] = {"clean": 0, "adversarial": 0}
                    class_correct[method_name] = {"clean": {}, "adversarial": {}}
            elif fields != selected_fields:
                raise ValueError(f"{path} changes prediction fields across rows")
            total += 1
            class_counts[label] = class_counts.get(label, 0) + 1
            for split in ("clean", "adversarial"):
                split_row = row[split]
                for method_name, field_name in selected_fields.items():
                    correct = int(int(split_row[field_name]) == label)
                    counts[method_name][split] += correct
                    class_correct[method_name][split][label] = (
                        class_correct[method_name][split].get(label, 0) + correct
                    )
                gates[split] += int(optional_value(row[split], "method_corrected", "atac_corrected", False))
                tau_sum[split] += float(optional_value(row[split], "method_tau", "atac_tau", 0.0))

    def balanced_accuracy(method: str, split: str) -> float:
        if not class_counts:
            return 0.0
        per_class = [
            class_correct[method][split].get(label, 0) / count
            for label, count in class_counts.items()
        ]
        return 100.0 * sum(per_class) / len(per_class)

    return {
        "n": total,
        "methods": {
            method_name: {
                "clean_accuracy": accuracy(split_counts["clean"], total),
                "robust_accuracy": accuracy(split_counts["adversarial"], total),
                "balanced_clean_accuracy": balanced_accuracy(method_name, "clean"),
                "balanced_robust_accuracy": balanced_accuracy(method_name, "adversarial"),
            }
            for method_name, split_counts in counts.items()
        },
        "diagnostics": {
            "clean_correction_rate": accuracy(gates["clean"], total),
            "adversarial_correction_rate": accuracy(gates["adversarial"], total),
            "clean_mean_tau": tau_sum["clean"] / total if total else 0.0,
            "adversarial_mean_tau": tau_sum["adversarial"] / total if total else 0.0,
        },
    }


def parse_prediction_specs(specs: list[str], method_name_override: str | None) -> list[tuple[str, Path, str]]:
    parsed = []
    for spec in specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
            path = Path(path)
            parsed.append((name, path, method_name_override or infer_method_name(name, path)))
        else:
            path = Path(spec)
            name = path.stem
            parsed.append((name, path, method_name_override or infer_method_name(name, path)))
    return parsed


def main():
    parser = argparse.ArgumentParser(description="Evaluate prediction JSONL artifacts.")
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
    parser.add_argument("--method-name", default=None, help="Override inferred method name for all artifacts.")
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
    for experiment_name, predictions_path, artifact_method_name in parse_prediction_specs(
        args.predictions, args.method_name
    ):
        metrics = evaluate_file(
            experiment_name,
            predictions_path,
            artifact_method_name,
            label_cache,
            expected_attack,
            include_baseline=experiment_name not in omit_baseline_for,
        )
        results = dict(metrics["methods"])
        experiment = scores["experiments"].setdefault(experiment_name, {"results": {}})
        for method_name, method_scores in results.items():
            if method_name == "clip" and method_name in experiment["results"]:
                continue
            if method_name in experiment["results"]:
                raise ValueError(f"Duplicate scores for method {method_name} in {experiment_name}")
            experiment["results"][method_name] = method_scores
        diagnostics = experiment["results"].setdefault("_diagnostics", {"artifacts": []})
        diagnostics["artifacts"].append(
            {
                "path": str(predictions_path),
                "artifact_method": artifact_method_name,
                "n": metrics["n"],
                **metrics["diagnostics"],
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

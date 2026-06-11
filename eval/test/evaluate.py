import argparse
import hashlib
import json
import math
import pickle
from pathlib import Path


SLICE = "test"
SPLIT_SEED = "clip-robust-eval-split-v1"
CANONICAL_EXPERIMENTS = {
    "cifar10": "cifar10_pgd4",
    "cifar100": "cifar100_pgd4",
}
DATASET_SPECS = {
    "cifar10": {"root": Path("data/downloads/cifar-10"), "labels_file": "test_batch", "labels_key": "labels"},
    "cifar100": {"root": Path("data/downloads/cifar-100"), "labels_file": "test", "labels_key": "fine_labels"},
}
EXPECTED_ATTACK = {
    "type": "pgd_linf",
    "epsilon": 4 / 255,
    "step_size": 1 / 255,
    "steps": 10,
    "random_start": True,
}


def in_slice(dataset_name: str, index: int) -> bool:
    key = f"{SPLIT_SEED}:{dataset_name}:{index}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest(), 16) % 2 == 1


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
        try:
            with labels_path.open("rb") as handle:
                batch = pickle.load(handle, encoding="latin1")
            cache[dataset_name] = [int(label) for label in batch[spec["labels_key"]]]
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            cache[dataset_name] = None
    return cache[dataset_name]


def verify_attack_metadata(row: dict) -> None:
    attack = row.get("attack")
    if attack is None:
        raise ValueError("Prediction row is missing required attack metadata")
    if attack.get("type") != EXPECTED_ATTACK["type"]:
        raise ValueError(f"Unexpected attack type: {attack.get('type')}")
    for key in ("epsilon", "step_size"):
        if not math.isclose(float(attack.get(key)), float(EXPECTED_ATTACK[key]), rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(f"Unexpected attack {key}: {attack.get(key)}")
    for key in ("steps", "random_start"):
        if attack.get(key) != EXPECTED_ATTACK[key]:
            raise ValueError(f"Unexpected attack {key}: {attack.get(key)}")


def accuracy(correct: int, total: int) -> float:
    return 100.0 * correct / total if total else 0.0


def balanced_accuracy(class_correct: dict[int, int], class_total: dict[int, int]) -> float:
    if not class_total:
        return 0.0
    return sum(class_correct.get(label, 0) / total for label, total in class_total.items()) * 100.0 / len(class_total)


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
    include_baseline: bool,
) -> tuple[dict[str, dict[str, float]], dict]:
    counts: dict[str, dict[str, int]] = {}
    class_totals = {"clean": {}, "adversarial": {}}
    class_counts: dict[str, dict[str, dict[int, int]]] = {}
    gates = {"clean": 0, "adversarial": 0}
    tau_sum = {"clean": 0.0, "adversarial": 0.0}
    total = 0
    skipped = 0
    selected_fields: dict[str, str] | None = None
    expected_dataset = expected_dataset_for_experiment(experiment_name)
    seen_indices = set()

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
            if index < 0 or (labels is not None and index >= len(labels)):
                raise ValueError(f"{path} row index {index} is outside {dataset_name} test split")
            if (dataset_name, index) in seen_indices:
                raise ValueError(f"{path} contains duplicate row for {dataset_name} index {index}")
            seen_indices.add((dataset_name, index))
            if not in_slice(dataset_name, index):
                skipped += 1
                continue
            label = int(row["label"])
            if labels is not None and label != labels[index]:
                raise ValueError(
                    f"{path} row label mismatch for {dataset_name} index {index}: "
                    f"artifact={label}, dataset={labels[index]}"
                )
            verify_attack_metadata(row)
            fields = prediction_fields(row, artifact_method_name, include_baseline)
            if selected_fields is None:
                selected_fields = fields
                for method_name in selected_fields:
                    counts[method_name] = {"clean": 0, "adversarial": 0}
                    class_counts[method_name] = {"clean": {}, "adversarial": {}}
            elif fields != selected_fields:
                raise ValueError(f"{path} changes prediction fields across rows")
            total += 1
            for split_name in ("clean", "adversarial"):
                split_row = row[split_name]
                class_totals[split_name][label] = class_totals[split_name].get(label, 0) + 1
                for method_name, field_name in selected_fields.items():
                    correct = int(int(split_row[field_name]) == label)
                    counts[method_name][split_name] += correct
                    class_counts[method_name][split_name][label] = (
                        class_counts[method_name][split_name].get(label, 0) + correct
                    )
                gates[split_name] += int(split_row.get("method_corrected", split_row.get("atac_corrected", False)))
                tau_sum[split_name] += float(split_row.get("method_tau", split_row.get("atac_tau", 0.0)))

    if total == 0:
        raise ValueError(f"{path} has no rows selected for the {SLICE} slice")
    results = {
        method_name: {
            "clean_accuracy": accuracy(split_counts["clean"], total),
            "robust_accuracy": accuracy(split_counts["adversarial"], total),
            "balanced_clean_accuracy": balanced_accuracy(
                class_counts[method_name]["clean"], class_totals["clean"]
            ),
            "balanced_robust_accuracy": balanced_accuracy(
                class_counts[method_name]["adversarial"], class_totals["adversarial"]
            ),
        }
        for method_name, split_counts in counts.items()
    }
    diagnostics = {
        "slice": SLICE,
        "split_seed": SPLIT_SEED,
        "n": total,
        "skipped_by_slice": skipped,
        "methods": sorted(counts),
        "clean_correction_rate": accuracy(gates["clean"], total),
        "adversarial_correction_rate": accuracy(gates["adversarial"], total),
        "clean_mean_tau": tau_sum["clean"] / total,
        "adversarial_mean_tau": tau_sum["adversarial"] / total,
    }
    return results, diagnostics


def parse_prediction_specs(specs: list[str] | None) -> list[tuple[str, Path, str]]:
    if not specs:
        discovered = []
        for path in sorted(Path("method/outputs").glob("cifar*_pgd4_*_predictions.jsonl")):
            stem = path.stem[: -len("_predictions")] if path.stem.endswith("_predictions") else path.stem
            dataset = stem.split("_pgd4_", 1)[0]
            if dataset in CANONICAL_EXPERIMENTS:
                experiment_name = CANONICAL_EXPERIMENTS[dataset]
                discovered.append((experiment_name, path, infer_method_name(experiment_name, path)))
        if not discovered:
            raise FileNotFoundError("No method/outputs/cifar*_pgd4_*_predictions.jsonl artifacts found")
        return discovered

    parsed = []
    for spec in specs:
        if "=" in spec:
            experiment_name, raw_path = spec.split("=", 1)
            path = Path(raw_path)
        else:
            path = Path(spec)
            stem = path.stem[: -len("_predictions")] if path.stem.endswith("_predictions") else path.stem
            dataset = stem.split("_pgd4_", 1)[0]
            experiment_name = CANONICAL_EXPERIMENTS.get(dataset, stem)
        parsed.append((experiment_name, path, infer_method_name(experiment_name, path)))
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the held-out test slice of prediction artifacts.")
    parser.add_argument(
        "predictions",
        nargs="*",
        help="Prediction artifact specs, either PATH or EXPERIMENT_NAME=PATH; defaults to discovered method outputs.",
    )
    parser.add_argument("--output", type=Path, default=Path("scoring/scores_test.json"))
    parser.add_argument(
        "--omit-baseline-for",
        nargs="*",
        default=["cifar100_pgd4"],
        help="Experiment names where baseline predictions are diagnostics only.",
    )
    args = parser.parse_args()

    prediction_specs = parse_prediction_specs(args.predictions)
    label_cache: dict[str, list[int] | None] = {}
    omit_baseline_for = set(args.omit_baseline_for)
    scores = {
        "slice": SLICE,
        "split": {"style": "sha256_index_parity", "seed": SPLIT_SEED, "parity": 1},
        "experiments": {},
    }
    for experiment_name, predictions_path, artifact_method_name in prediction_specs:
        results, diagnostics = evaluate_file(
            experiment_name,
            predictions_path,
            artifact_method_name,
            label_cache,
            include_baseline=experiment_name not in omit_baseline_for,
        )
        experiment = scores["experiments"].setdefault(
            experiment_name,
            {"slice": SLICE, "results": {"_diagnostics": {"slice": SLICE, "artifacts": []}}},
        )
        for method_name, method_scores in results.items():
            if method_name == "clip" and method_name in experiment["results"]:
                continue
            if method_name in experiment["results"]:
                raise ValueError(f"Duplicate scores for method {method_name} in {experiment_name}")
            experiment["results"][method_name] = method_scores
        experiment["results"]["_diagnostics"]["artifacts"].append(
            {"path": str(predictions_path), "artifact_method": artifact_method_name, **diagnostics}
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()

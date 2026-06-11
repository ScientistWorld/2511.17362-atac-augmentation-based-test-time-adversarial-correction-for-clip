import argparse
from pathlib import Path

from method.atac_clip import run


def parse_args():
    parser = argparse.ArgumentParser(description="Run the no-defense CLIP baseline output format.")
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"), default="cifar10")
    parser.add_argument("--cifar10-root", type=Path, default=Path("data/downloads/cifar-10"))
    parser.add_argument("--cifar100-root", type=Path, default=Path("data/downloads/cifar-100"))
    parser.add_argument("--clip-checkpoint", type=Path, default=Path("data/downloads/ViT-B-32.pt"))
    parser.add_argument("--output", type=Path, default=Path("baseline/outputs/cifar10_clip_predictions.jsonl"))
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epsilon", type=float, default=4 / 255)
    parser.add_argument("--step-size", type=float, default=1 / 255)
    parser.add_argument("--attack-steps", type=int, default=10)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.alpha = 7.0
    args.tau_threshold = 0.85
    args.drift_direction = "recovery"
    args.no_random_start = False
    run(args)

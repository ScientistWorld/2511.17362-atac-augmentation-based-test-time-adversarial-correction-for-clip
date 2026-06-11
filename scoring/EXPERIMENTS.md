# Experiments

## cifar10_pgd4_atac

This experiment checks whether a zero-shot CLIP defense improves classification accuracy on adversarial CIFAR-10 images while keeping clean-image accuracy usable. It is the minimum benchmark for the paper's central robustness-without-finetuning claim.

## cifar100_pgd4_atac

This experiment checks the same adversarial robustness and clean-utility question on CIFAR-100, where the larger label space makes zero-shot classification more fine-grained. It adds a second dataset setting for the central claim without changing the attack or model protocol.

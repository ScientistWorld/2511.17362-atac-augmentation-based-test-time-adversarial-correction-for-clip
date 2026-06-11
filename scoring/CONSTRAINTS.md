# Constraints

Hold fixed for comparable scores:
- Datasets: CIFAR-10 and CIFAR-100 test splits from `data/downloads/cifar-10` and `data/downloads/cifar-100`.
- Class prompts: `a photo of a {class}.` for the standard CIFAR-10 or CIFAR-100 class names.
- Backbone for the reference experiment: OpenAI CLIP ViT-B/32 checkpoint.
- Attack: untargeted PGD, epsilon 4/255, step size 1/255, 10 steps, random start.
- Metrics: report robust accuracy, clean accuracy, and balanced variants on the same evaluated sample set.

Future methods may change inference-time defenses, but should not weaken the attack, change labels, use training labels from the test set, or score on a different sample set without creating a clearly named new experiment.

## Compliance Checklist

- [ ] CIFAR-10 and CIFAR-100 test data are unchanged.
- [ ] CLIP ViT-B/32 checkpoint is used for the scored reference experiments.
- [ ] Prompt template is `a photo of a {class}.`
- [ ] PGD attack settings match epsilon 4/255, step size 1/255, 10 steps, and random start.
- [ ] Clean and adversarial predictions are evaluated on the same images, with balanced metrics computed over the same rows.

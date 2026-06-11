# Direction

This gym is for inference-time adversarial robustness of CLIP-style zero-shot classifiers. The research problem is to improve robustness to small image-space perturbations without training a task-specific classifier or sacrificing clean zero-shot utility.

Future work should stay in the family of test-time defenses, feature corrections, prompt/image transformations, or related CLIP inference modifications. Methods may change how images, prompts, or representations are processed at inference time, but the scored task remains zero-shot classification with the fixed CLIP backbone and fixed adversarial evaluation protocol.

Out-of-bounds approaches include supervised CIFAR training, replacing CLIP with a task-specific classifier, weakening the adversary, changing the labels or prompt set, or using external labeled data to tune directly on the scored test distribution.

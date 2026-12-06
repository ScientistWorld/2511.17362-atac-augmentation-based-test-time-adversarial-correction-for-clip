# Experiments

All four experiments score one defense of a frozen zero-shot CLIP ViT-B/32 on the same pool of images. The pool mixes clean images with images attacked by a fixed PGD adversary (L-inf, 4/255, 10 steps) that targets undefended CLIP. The defense does not know which images are attacked or how.

## cifar10_pgd4

Checks the central claim on CIFAR-10. A test-time defense can restore correct zero-shot predictions on images under an untargeted attack (`robust_accuracy`) while keeping clean accuracy close to undefended CLIP's (`clean_accuracy`). Clean accuracy is the constraint: losing more than 10 points of it, relative to undefended CLIP, fails the run.

## cifar100_pgd4

The same question on CIFAR-100, where 100 fine-grained classes make zero-shot classification harder and errors easier to make.

## cifar10_targeted_pgd4

Robust accuracy (w.r.t. the true label) on CIFAR-10 images attacked toward a randomly chosen wrong class. Checks whether the defense still recovers the true class when the attack carries less information about the true label. This is the setting where the paper's own analysis finds its method much weaker, so it is where most headroom lies.

## cifar100_targeted_pgd4

The targeted-attack question on CIFAR-100. The reference is weakest here.

# Direction

This gym is about test-time adversarial robustness for CLIP-style zero-shot classifiers. The research problem is to classify adversarially perturbed images correctly with a frozen CLIP ViT-B/32, without training a task-specific classifier and without giving up clean zero-shot accuracy.

In scope are inference-time defenses and CLIP inference changes:
- how the input image is processed or augmented;
- how CLIP is queried, e.g. several views or different prompts;
- how image and text embeddings are used and corrected;
- deciding whether an input looks attacked.

The reference leaves the most room on targeted attacks, where it recovers only 62% (CIFAR-10) and 27% (CIFAR-100) of images. There is also room on the untargeted attack (84% / 73% robust) and in the clean-accuracy cost.

Out of bounds:
- supervised training on CIFAR or other labelled data;
- replacing or supplementing CLIP ViT-B/32 with other pretrained networks;
- weakening or modifying the adversary;
- looking up the public CIFAR test split;
- pooling information across test images.

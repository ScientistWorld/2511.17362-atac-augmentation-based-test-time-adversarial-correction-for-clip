# Overview

ATAC (Su & Balogh, arXiv 2511.17362) is a training-free, test-time defense for CLIP zero-shot classification. It watches how CLIP image embeddings move under a few simple augmentations to decide whether an input was attacked. If it was, it corrects the embedding before classification.

This gym reproduces it on CIFAR-10 and CIFAR-100 with CLIP ViT-B/32. The evaluator owns a fixed PGD attack (eps 4/255, untargeted and targeted) against undefended CLIP, and the hidden test inputs and answers. It calls each defense as an image-to-label function. A defense is scored on robust accuracy under both attacks and on clean accuracy, and fails if it loses more than 10 clean-accuracy points relative to undefended CLIP.

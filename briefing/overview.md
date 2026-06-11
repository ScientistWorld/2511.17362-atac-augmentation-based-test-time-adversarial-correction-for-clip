# Overview

ATAC is a test-time defense for CLIP zero-shot classification. It uses how CLIP image embeddings move under simple augmentations to detect adversarially perturbed inputs and correct their embeddings before classification.

This workspace packages CIFAR-10 and CIFAR-100 reproductions: generate 10-step PGD adversarial examples for CLIP ViT-B/32, run both undefended CLIP and ATAC, and score robust accuracy together with clean accuracy.

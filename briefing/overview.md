# Overview

- **Paper ID:** <!-- e.g. 1706.03762 -->
- **Title:** <!-- e.g. Attention Is All You Need -->
- **Domain:** <!-- e.g. Computer Vision / Object Detection -->
- **TL;DR:** <!-- One sentence: what this paper does and why it matters -->

## Short Summary

<!-- 3-5 sentences covering the problem, approach, and main findings -->

## Key Results

<!-- 2-3 bullet points: main findings or numbers in bullet points -->
# Overview

ATAC is a test-time defense for CLIP zero-shot classification. It uses how CLIP image embeddings move under simple augmentations to detect adversarially perturbed inputs and correct their embeddings before classification.

This workspace packages CIFAR-10 and CIFAR-100 reproductions: generate 10-step PGD adversarial examples for CLIP ViT-B/32, run both undefended CLIP and ATAC, and score robust accuracy together with clean accuracy.

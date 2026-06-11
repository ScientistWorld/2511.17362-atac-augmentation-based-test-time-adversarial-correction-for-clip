#!/bin/bash
# Downloads required external resources.
# Estimated download size: 501 MiB compressed/on disk
#   - CIFAR-10 python archive: 163 MiB download, 178 MiB extracted
#   - OpenAI CLIP ViT-B/32 checkpoint: 338 MiB

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads tmp

if [ ! -e data/downloads/ViT-B-32.pt ]; then
  curl -L \
    https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt \
    -o data/downloads/ViT-B-32.pt
  echo "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af  data/downloads/ViT-B-32.pt" | sha256sum -c -
fi

if [ ! -e data/downloads/cifar-10 ]; then
  curl -L https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz -o tmp/cifar-10-python.tar.gz
  tar -xzf tmp/cifar-10-python.tar.gz -C tmp
  mv tmp/cifar-10-batches-py data/downloads/cifar-10
fi

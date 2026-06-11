#!/bin/bash
# Downloads required external resources.
# Estimated download size: 662 MiB compressed, roughly 340 MiB extracted plus checkpoint
#   - CIFAR-10 python archive: 163 MiB download, 178 MiB extracted
#   - CIFAR-100 python archive: 161 MiB download, 161 MiB extracted
#   - OpenAI CLIP ViT-B/32 checkpoint: 338 MiB

set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data/downloads tmp
tmp_dir="$(mktemp -d tmp/download.XXXXXX)"
trap 'rm -rf "$tmp_dir"' EXIT

fetch() {
  curl -fL --retry 3 --connect-timeout 20 "$1" -o "$2"
}

if [ ! -e data/downloads/ViT-B-32.pt ]; then
  fetch \
    https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt \
    "$tmp_dir/ViT-B-32.pt"
  echo "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af  $tmp_dir/ViT-B-32.pt" | sha256sum -c -
  mv "$tmp_dir/ViT-B-32.pt" data/downloads/ViT-B-32.pt
fi

if [ ! -e data/downloads/cifar-10 ]; then
  fetch https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz "$tmp_dir/cifar-10-python.tar.gz"
  tar -xzf "$tmp_dir/cifar-10-python.tar.gz" -C "$tmp_dir"
  mv "$tmp_dir/cifar-10-batches-py" data/downloads/cifar-10
fi

if [ ! -e data/downloads/cifar-100 ]; then
  fetch https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz "$tmp_dir/cifar-100-python.tar.gz"
  tar -xzf "$tmp_dir/cifar-100-python.tar.gz" -C "$tmp_dir"
  mv "$tmp_dir/cifar-100-python" data/downloads/cifar-100
fi

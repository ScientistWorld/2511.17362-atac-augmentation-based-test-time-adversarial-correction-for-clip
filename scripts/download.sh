#!/bin/bash
# Downloads required external resources into data/downloads/ (idempotent).
# Estimated download size: ~662 MiB
#   - OpenAI CLIP ViT-B/32 checkpoint: 338 MiB
#   - CIFAR-10 python archive: 163 MiB (training batches + class names kept, ~148 MiB)
#   - CIFAR-100 python archive: 161 MiB (training split + class names kept, ~148 MiB)
#
# Only the CIFAR *training* splits are kept: they feed the visible train slice
# (eval/train). The CIFAR test splits are the hidden test; the evaluator holds its
# own copy of those images and labels in eval/test/assets/, so any test split
# found under data/downloads/ is removed.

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

# A dataset directory that is a symlink to a full archive would expose the test split:
# drop the link itself (never its target) and rebuild a train-only directory.
for d in cifar-10 cifar-100; do
  if [ -L "data/downloads/$d" ]; then
    rm "data/downloads/$d"
  fi
done

cifar10_ok=1
for f in batches.meta data_batch_1 data_batch_2 data_batch_3 data_batch_4 data_batch_5; do
  [ -e "data/downloads/cifar-10/$f" ] || cifar10_ok=0
done
if [ "$cifar10_ok" -eq 0 ]; then
  fetch https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz "$tmp_dir/cifar-10-python.tar.gz"
  tar -xzf "$tmp_dir/cifar-10-python.tar.gz" -C "$tmp_dir"
  mkdir -p data/downloads/cifar-10
  for f in batches.meta data_batch_1 data_batch_2 data_batch_3 data_batch_4 data_batch_5; do
    mv "$tmp_dir/cifar-10-batches-py/$f" data/downloads/cifar-10/
  done
fi
rm -f data/downloads/cifar-10/test_batch

if [ ! -e data/downloads/cifar-100/train ] || [ ! -e data/downloads/cifar-100/meta ]; then
  fetch https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz "$tmp_dir/cifar-100-python.tar.gz"
  tar -xzf "$tmp_dir/cifar-100-python.tar.gz" -C "$tmp_dir"
  mkdir -p data/downloads/cifar-100
  mv "$tmp_dir/cifar-100-python/train" "$tmp_dir/cifar-100-python/meta" data/downloads/cifar-100/
fi
rm -f data/downloads/cifar-100/test

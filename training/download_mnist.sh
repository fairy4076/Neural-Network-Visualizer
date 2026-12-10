#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="$(cd "$(dirname "$0")" && pwd)/data"
mkdir -p "$DATA_DIR"

BASE_URL="https://storage.googleapis.com/cvdf-datasets/mnist"
FILES=(
  "train-images-idx3-ubyte.gz"
  "train-labels-idx1-ubyte.gz"
  "t10k-images-idx3-ubyte.gz"
  "t10k-labels-idx1-ubyte.gz"
)

for f in "${FILES[@]}"; do
  echo "Downloading $f..."
  curl -fsSL -o "$DATA_DIR/$f" "$BASE_URL/$f"
  gzip -dkf "$DATA_DIR/$f"
done

echo "MNIST dataset ready in $DATA_DIR"

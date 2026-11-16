#!/usr/bin/env bash
# Mac: pull GPU results from release `gpu-results` and extract them at the repo root.
#   scripts/mac_fetch_factors.sh gpu_noid_s5 gpu_mi4_s5
#   scripts/mac_fetch_factors.sh --embeddings
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bundles
for NAME in "$@"; do
  if [ "$NAME" = --embeddings ]; then ASSET=gpu-embeddings.tar; else ASSET="gpu-factors-$NAME.tar"; fi
  gh release download gpu-results --pattern "$ASSET" --dir bundles --clobber
  tar -xf "bundles/$ASSET"
  echo "extracted $ASSET"
done

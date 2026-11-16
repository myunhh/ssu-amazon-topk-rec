#!/usr/bin/env bash
# GPU box: upload results to release `gpu-results` so the Mac can pull them.
#   scripts/gpu_push_factors.sh gpu_noid_s5 gpu_mi4_s5       # factor files of finished experts (method.json, receipts, seed*.npz)
#   scripts/gpu_push_factors.sh --embeddings                  # E2 embeddings under artifacts/gpu (needed on the Mac for E4)
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=gpu-results
mkdir -p bundles
gh release view "$TAG" >/dev/null 2>&1 || gh release create "$TAG" --title "GPU ladder results" \
  --notes "Factor files and embeddings produced on the GPU box (extract at the repo root)."
for NAME in "$@"; do
  if [ "$NAME" = --embeddings ]; then
    OUT=bundles/gpu-embeddings.tar
    find artifacts/gpu -maxdepth 1 -type f \( -name 'item_*.npy' -o -name 'item_*.json' \) ! -name '*_limit*' -print0 \
      | tar -cf "$OUT" --null -T -
  else
    OUT="bundles/gpu-factors-$NAME.tar"
    find "runs/gpu_ladder/$NAME" -type f \( -name method.json -o -name receipt.json -o -name 'seed*.npz' \) -print0 \
      | tar -cf "$OUT" --null -T -
  fi
  gh release upload "$TAG" "$OUT" --clobber
  echo "uploaded $OUT -> release $TAG"
done

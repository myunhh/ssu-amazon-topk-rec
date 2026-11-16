#!/usr/bin/env bash
# Mac: lock + pack the binary inputs the GPU box cannot regenerate, upload them as assets of release `gpu-inputs-v1`.
#   scripts/mac_pack_inputs.sh core     # 3 embedding files (~135MB) — enough for E1 and the E2 text arm
#   scripts/mac_pack_inputs.sh images   # item images + pinned FashionSigLIP snapshot (~1.3GB) — E2 image arm, E3
set -euo pipefail
cd "$(dirname "$0")/.."
GROUP="${1:?usage: mac_pack_inputs.sh core|images}"
TAG=gpu-inputs-v1
F=runs/leaderboard_push_20261114/fashion
mkdir -p bundles

.venv/bin/python -m src.gpu.inputs lock --group "$GROUP"
case "$GROUP" in
  core) FILES=(artifacts/item_bge_large_rich.npy artifacts/item_cat_tokens.npy "$F/item_fashion_siglip.npy" "$F/item_fashion_siglip.json") ;;
  images) FILES=("$F/images" "$F/images_manifest.json" "$F/model") ;;
  *) echo "unknown group: $GROUP" >&2; exit 2 ;;
esac
COPYFILE_DISABLE=1 tar -cf "bundles/gpu-inputs-$GROUP.tar" "${FILES[@]}"  # no AppleDouble ._* entries for the Linux box
gh release view "$TAG" >/dev/null 2>&1 || gh release create "$TAG" --title "GPU ladder binary inputs" \
  --notes "Binary inputs for src/gpu (extract at the repo root). Hashes: src/gpu/inputs.lock.json."
gh release upload "$TAG" "bundles/gpu-inputs-$GROUP.tar" --clobber
echo "uploaded bundles/gpu-inputs-$GROUP.tar -> release $TAG; commit src/gpu/inputs.lock.json"

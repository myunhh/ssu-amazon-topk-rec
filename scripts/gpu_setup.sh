#!/usr/bin/env bash
# GPU box (Linux + CUDA), run once from the repo root after `git clone`:
#   scripts/gpu_setup.sh            # env + competition data + core inputs + verification
#   scripts/gpu_setup.sh images     # additionally fetch item images + FashionSigLIP snapshot (E2 image arm, E3)
# Needs: uv (https://docs.astral.sh/uv/), gh (authenticated for this private repo), Kaggle credentials
# (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY) with the competition rules accepted.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=gpu-inputs-v1

[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-gpu.txt

.venv/bin/python - <<'PY'
import kagglehub
print("competition data:", kagglehub.competition_download("ssu-data-science-amazon-top-k-recommendation"))
PY

mkdir -p bundles
for GROUP in core "$@"; do
  gh release download "$TAG" --pattern "gpu-inputs-$GROUP.tar" --dir bundles --clobber
  tar -xf "bundles/gpu-inputs-$GROUP.tar"
  .venv/bin/python -m src.gpu.inputs verify --group "$GROUP"
done

.venv/bin/python -m src.gpu.worlds verify
.venv/bin/python - <<'PY'
import torch
print({"torch": torch.__version__, "cuda": torch.cuda.is_available(),
       "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
       "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if torch.cuda.is_available() else None})
PY
# the remaining test files (emit, gram_swap) need the Mac-only reranker stack
.venv/bin/python -m pytest tests/test_gpu_factors.py tests/test_gpu_encode.py tests/test_gpu_inputs.py tests/test_gpu_ft.py \
  tests/test_gpu_worlds.py -q

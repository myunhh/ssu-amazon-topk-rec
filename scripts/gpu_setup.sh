#!/usr/bin/env bash
# Server (Linux + CUDA), from the repo root after `git clone`. Safe to re-run.
#   scripts/gpu_setup.sh                 # env + competition data + core inputs + verification
#   scripts/gpu_setup.sh stack           # + reranker inputs (7 worlds x 101 features, ~19GB download, 27GB on disk) and its self-check
#   scripts/gpu_setup.sh images          # + item images and the FashionSigLIP snapshot (E2 image arm, E3)
#   scripts/gpu_setup.sh gram            # + Content-Gram inputs (E4)
# Several groups can be given at once. Needs: uv (https://docs.astral.sh/uv/), gh (authenticated for this private repo),
# Kaggle credentials (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY) with the competition rules accepted.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -s)" = Linux ] || { echo "Run setup on the Linux GPU server; the Mac environment must stay unchanged." >&2; exit 2; }
PY=.venv/bin/python

[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --python "$PY" -r requirements-gpu.txt

"$PY" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch before continuing.")
print({"torch": torch.__version__, "cuda": True, "gpu": torch.cuda.get_device_name(0),
       "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)})
PY

"$PY" - <<'PY'
import kagglehub
print("competition data:", kagglehub.competition_download("ssu-data-science-amazon-top-k-recommendation"))
PY
"$PY" -m src.gpu.ordering verify

mkdir -p bundles
for GROUP in core "$@"; do
  case "$GROUP" in
    core | images)
      gh release download gpu-inputs-v1 --pattern "gpu-inputs-$GROUP.tar" --dir bundles --clobber
      tar -xf "bundles/gpu-inputs-$GROUP.tar"
      rm -f "bundles/gpu-inputs-$GROUP.tar"
      "$PY" -m src.gpu.inputs verify --group "$GROUP"
      ;;
    stack | gram) "$PY" -m src.gpu.bundle fetch --group "$GROUP" ;;
    *) echo "unknown group: $GROUP (core is implicit; images, stack, gram)" >&2; exit 2 ;;
  esac
done

"$PY" -m src.gpu.worlds verify
RUN_TRAINING_TESTS=1 "$PY" -m pytest tests/test_gpu_*.py -q
# with the reranker inputs present: the Mac's saved models and submission 41 must be reproduced without any training
[ ! -f runs/attn2_v1/frames/test/X.npy ] || "$PY" -m src.gpu.stack check

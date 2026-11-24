#!/usr/bin/env bash
# Linux CUDA setup in the active Conda environment.
#   scripts/gpu_setup.sh --env-only  # install dependencies and verify CUDA
#   scripts/gpu_setup.sh             # also download raw data and generate encoder features
# Training, validation, improvement trials and submission.csv: ./run_pipeline.sh
# Requires Kaggle credentials and accepted competition rules; no private release or transferred inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -s)" = Linux ] || { echo "Run setup on the Linux GPU server." >&2; exit 2; }
[ -n "${CONDA_PREFIX:-}" ] || { echo "Activate a Conda environment before running this command." >&2; exit 2; }
PY="$CONDA_PREFIX/bin/python"
[ -x "$PY" ] || { echo "Conda Python is not executable: $PY" >&2; exit 2; }
if [ "$#" -gt 1 ] || { [ "$#" -eq 1 ] && [ "$1" != --env-only ]; }; then
  echo "usage: scripts/gpu_setup.sh [--env-only]" >&2
  exit 2
fi

"$PY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
"$PY" -m pip install -r requirements-gpu.txt
"$PY" scripts/gpu_repair_wheel.py
"$PY" -m pip check

"$PY" - <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch before continuing.")
x = torch.ones((64, 64), device="cuda", requires_grad=True)
(x @ x).sum().backward()
torch.cuda.synchronize()
torch.testing.assert_close(x.grad, torch.full_like(x, 128))
print({"python": sys.executable, "torch": torch.__version__, "cuda": True, "cuda_version": torch.version.cuda,
       "gpu": torch.cuda.get_device_name(0), "cuda_smoke": "matmul_backward_ok",
       "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)})
PY
[ "${1:-}" != --env-only ] || exit 0

"$PY" -u -B -m src.gpu.prepare all

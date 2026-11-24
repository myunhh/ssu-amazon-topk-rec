#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[ -n "${CONDA_PREFIX:-}" ] || { echo "Activate the configured Conda environment first." >&2; exit 2; }
PY="$CONDA_PREFIX/bin/python"
[ -x "$PY" ] || { echo "Conda Python is not executable: $PY" >&2; exit 2; }
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
exec "$PY" -u -B -m src.gpu.pipeline "$@"

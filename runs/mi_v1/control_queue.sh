#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
export OMP_NUM_THREADS=2
PY=(.venv/bin/python -u -m src.mi_pipeline)
while [ ! -f runs/attn2_v1/frames/s0/rank_mi4.npy ]; do sleep 60; done
$PY train --tag b3x --k 0 --epochs 7 --worlds g1 g2 g3 s0 --seeds 10 11 12 && \
$PY feats --tag b3x --frames g1 g2 g3 s0 --seeds 10 11 12
echo CONTROL_DONE $?

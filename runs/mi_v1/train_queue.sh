#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
export OMP_NUM_THREADS=2
PY=(.venv/bin/python -u -m src.mi_pipeline)
$PY train --tag mi4 --k 4 --epochs 7 --worlds g1 g2 g3 s0 --seeds 0 1 2 && \
$PY feats --tag mi4 --frames g1 g2 g3 s0 --seeds 0 1 2 && \
$PY train --tag mi4 --k 4 --epochs 7 --worlds s1 s2 full --seeds 0 1 2 && \
$PY feats --tag mi4 --frames s1 s2 test --seeds 0 1 2
echo QUEUE_DONE $?

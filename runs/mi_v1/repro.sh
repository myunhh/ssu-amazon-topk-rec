#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
.venv/bin/python -u -m src.mi_pipeline eval --name repro_cf_bag1 --extra --bag 1
.venv/bin/python -u -c "
import numpy as np
a=np.load('runs/mi_v1/preds/repro_cf_bag1_seed0.npy'); b=np.load('runs/sim_v1/preds/C2_count0.8_J3_t0_seed0.npy')
print('REPRO max abs diff', float(np.abs(a-b).max()), 'identical', bool((a==b).all()))"

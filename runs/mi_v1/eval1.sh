#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
.venv/bin/python -u -m src.mi_pipeline eval --name mi4_cf_bag1 --tag mi4 --bag 1
.venv/bin/python -u -c "
import numpy as np, json
from src import boost_cv as B, sim_deploy as S
den=S.outer_eval()['den']
a=np.load('runs/mi_v1/mi4_cf_bag1_hits.npy'); b=np.load('runs/mi_v1/repro_cf_bag1_hits.npy')
print('MI4 vs seed-matched base', json.dumps(B.compare(a,b,den)))"

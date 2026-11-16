#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
while [ ! -f runs/attn2_v1/cpu_pipe4.done ]; do sleep 20; done
runs/attn2_v1/run.sh sub27 src.attn2_rerank submit --out submissions/27_rerank_aug4split_xgb_calib0.15_edge1.5.csv --k 1 2 3 --tag aug123
echo done > runs/attn2_v1/sub27.done

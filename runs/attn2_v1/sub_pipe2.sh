#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
R=runs/attn2_v1/run.sh
$R test_aug12_rt src.attn2_rerank submit --out runs/attn2_v1/test_aug12_rt.csv --k 1 2 --extra z_rt rank_rt --tag aug12_rt
while [ ! -f runs/attn2_v1/cpu_pipe4.done ]; do sleep 20; done
$R test_aug123 src.attn2_rerank submit --out runs/attn2_v1/test_aug123.csv --k 1 2 3 --tag aug123
echo done > runs/attn2_v1/sub_pipe2.done

#!/bin/zsh
# one CPU-heavy job at a time (two at once + GPU training thrashed swap)
cd /Users/myunhh/orca/workspaces/DataScience
R=runs/attn2_v1/run.sh
while pgrep -f "submit --out runs/attn2_v1/test_aug12_rt.csv" > /dev/null; do sleep 15; done
$R test_aug123 src.attn2_rerank submit --out runs/attn2_v1/test_aug123.csv --k 1 2 3 --tag aug123
$R aug123_rt src.attn2_rerank cvaug --name aug123_rt --k 1 2 3 --extra z_rt rank_rt --paired-ref aug123
echo done > runs/attn2_v1/seq_pipe.done

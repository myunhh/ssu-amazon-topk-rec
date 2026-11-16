#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
while [ ! -f runs/attn2_v1/v_rev_s0/summary.json ]; do sleep 15; done
R=runs/attn2_v1/run.sh
tr() { name=$1; shift; [ -f runs/attn2_v1/$name/summary.json ] || $R $name src.attn2 --out runs/attn2_v1/$name "$@"; }
tr v_rt_s1 --review --time --seed 1
tr v_rt_s2 --review --time --seed 2
tr v_rtq_s0 --review --time --tq --tq-aux 0.5
runs/attn2_v1/run.sh enc_bge_large src.encode_large BAAI/bge-large-en-v1.5 bge_large_rich
tr v_rt_bgel_s0 --review --time --meta text,bge_large_rich
echo done > runs/attn2_v1/queue2.done

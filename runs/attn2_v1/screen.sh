#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
while [ ! -f runs/boost_v1/split3/attn_s9/model.pt ]; do sleep 20; done
R=runs/attn2_v1/run.sh
tr() { name=$1; shift; [ -f runs/attn2_v1/$name/summary.json ] || $R $name src.attn2 --out runs/attn2_v1/$name "$@"; }
tr v_rt_s0 --review --time
tr v_rev_s0 --review
tr v_time_s0 --time
tr v_ctrl_s0
tr v_rtq_s0 --review --time --tq --tq-aux 0.5
runs/attn2_v1/run.sh enc_bge_large src.encode_large BAAI/bge-large-en-v1.5 bge_large_rich
tr v_rt_bgel_s0 --review --time --meta text,bge_large_rich
echo done > runs/attn2_v1/screen.done

#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
R=runs/attn2_v1/run.sh
w() { while [ ! -f $1 ]; do sleep 20; done; }
ck() { echo runs/attn2_v1/$1_s0/model.pt runs/attn2_v1/$1_s1/model.pt runs/attn2_v1/$1_s2/model.pt; }
w runs/attn2_v1/aug123_hits.npy
w runs/attn2_v1/queue3.frame_2
$R feats_s1 src.attn2_rerank feats --frame s1 --name rt --ckpts $(ck v_rt_k1)
$R feats_s2 src.attn2_rerank feats --frame s2 --name rt --ckpts $(ck v_rt_k2)
$R aug12_rt src.attn2_rerank cvaug --name aug12_rt --k 1 2 --extra z_rt rank_rt
$R sub27 src.attn2_rerank submit --out submissions/27_rerank_aug4split_xgb_calib0.15_edge1.5.csv --k 1 2 3 --tag aug123
w runs/attn2_v1/queue3.frame_full
$R feats_test src.attn2_rerank feats --frame test --name rt --ckpts $(ck v_rt_full)
w runs/attn2_v1/queue3.frame_3
$R feats_s3 src.attn2_rerank feats --frame s3 --name rt --ckpts $(ck v_rt_k3)
$R aug123_rt src.attn2_rerank cvaug --name aug123_rt --k 1 2 3 --extra z_rt rank_rt --paired-ref aug123
echo done > runs/attn2_v1/cpu_pipe2.done

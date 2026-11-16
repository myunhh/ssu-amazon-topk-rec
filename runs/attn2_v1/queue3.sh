#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
while [ ! -f runs/attn2_v1/v_rt_s1/summary.json ]; do sleep 15; done
R=runs/attn2_v1/run.sh
tr() { name=$1; shift; [ -f runs/attn2_v1/$name/summary.json ] || $R $name src.attn2 --out runs/attn2_v1/$name "$@"; }
ep() { python3 -c "import json;print(json.load(open('runs/attn2_v1/v_rt_s$1/summary.json'))['best_epoch'])"; }
tr v_rt_s2 --review --time --seed 2
tr v_rtq_s0 --review --time --tq --tq-aux 0.5
for k in 1 2 full 3; do
  for s in 0 1 2; do
    E=$(ep $s)
    if [ $k = full ]; then tr v_rt_full_s$s --review --time --seed $s --full --epochs $E
    else tr v_rt_k${k}_s$s --review --time --seed $s --split-seed $k --no-eval --epochs $E; fi
  done
  echo $k > runs/attn2_v1/queue3.frame_$k
done
echo splits_done > runs/attn2_v1/queue3.splits_done
$R enc_bge_large src.encode_large BAAI/bge-large-en-v1.5 bge_large_rich
tr v_rt_bgel_s0 --review --time --meta text,bge_large_rich
echo done > runs/attn2_v1/queue3.done

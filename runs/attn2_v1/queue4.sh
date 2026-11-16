#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
while [ ! -f runs/attn2_v1/queue3.done ]; do sleep 20; done
R=runs/attn2_v1/run.sh
tr() { name=$1; shift; [ -f runs/attn2_v1/$name/summary.json ] || $R $name src.attn2 --out runs/attn2_v1/$name "$@"; }
tr sc_d256_u100 --review --time --d 256
tr sc_d128_u50 --review --time --user-frac 0.5
tr sc_d256_u50 --review --time --d 256 --user-frac 0.5
tr sc_d512_u100 --review --time --d 512 --heads 8
tr sc_d512_u50 --review --time --d 512 --heads 8 --user-frac 0.5
tr sc_d128_l4_u100 --review --time --layers 4
echo done > runs/attn2_v1/queue4.done

#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
while pgrep -f mi_queue1.sh >/dev/null; do sleep 20; done
COMMON=(--meta text --cats --layers 2 --heads 4 --dropout 0.2 --mask-ratio 0.2 --max-len 64 --lr 1e-3 --wd 0.01 --batch 256 --views 2 --epochs 60 --patience 4 --val-frac 0.2 --split random --split-seed 0 --arch multi-interest --mi-readout tokens --mi-tau 0.5)
for spec in "4 1 128" "4 2 128" "8 0 128" "4 0 256"; do
  k=${spec%% *}; rest=${spec#* }; s=${rest% *}; d=${rest#* }
  name=a20_mi_tokens${k}_s${s}; [ $d = 256 ] && name=a20_mi_tokens${k}_d256_s${s}
  [ -f runs/$name/summary.json ] && continue
  OMP_NUM_THREADS=2 PYTHONPATH=$PWD .venv/bin/python -u -m src.train --out runs/$name --num-interests $k --d $d --seed $s $COMMON > runs/$name.log 2>&1
done

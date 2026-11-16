#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
COMMON=(--meta text --cats --d 128 --layers 2 --heads 4 --dropout 0.2 --mask-ratio 0.2 --max-len 64 --lr 1e-3 --wd 0.01 --batch 256 --views 2 --epochs 60 --patience 4 --val-frac 0.2 --split random --split-seed 0)
for spec in "tokens 2" "tokens 4" "cross 4" "cross 2"; do
  r=${spec% *}; k=${spec#* }
  name=a20_mi_${r}${k}_s0
  [ -f runs/$name/summary.json ] && continue
  OMP_NUM_THREADS=2 PYTHONPATH=$PWD .venv/bin/python -u -m src.train --out runs/$name --arch multi-interest --num-interests $k --mi-readout $r --mi-tau 0.5 --seed 0 $COMMON > runs/$name.log 2>&1
done

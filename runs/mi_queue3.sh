#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
while pgrep -f "mi_queue[12].sh" >/dev/null; do sleep 20; done
COMMON=(--meta text --cats --d 128 --layers 2 --heads 4 --dropout 0.2 --mask-ratio 0.2 --max-len 64 --lr 1e-3 --wd 0.01 --batch 256 --views 2 --epochs 60 --patience 4 --val-frac 0.2 --split random --split-seed 0 --arch multi-interest --mi-readout tokens)
name=a20_mi_tokens4_meanctl_s0
[ -f runs/$name/summary.json ] || OMP_NUM_THREADS=2 PYTHONPATH=$PWD .venv/bin/python -u -m src.train --out runs/$name --num-interests 4 --mi-tau 100 --mi-fixed-tau --seed 0 $COMMON > runs/$name.log 2>&1

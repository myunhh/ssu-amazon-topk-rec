#!/bin/bash
# usage: run_fit.sh <batch-label> <config names...>   (detached tmux; log + exit file in dse_results/logs)
label=$1; shift
repo=/home/yhmin/ssu-amazon-topk-rec
cd $repo/runs/cf_candidate_upgrade/execution
PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u $repo/scripts/dse_rerank.py fit "$@" 2>&1 | tee $repo/dse_results/logs/$label.log
echo ${PIPESTATUS[0]} > $repo/dse_results/logs/$label.exit

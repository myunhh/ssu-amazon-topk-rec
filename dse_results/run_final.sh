#!/bin/bash
# Final-case export of the frozen candidate (dse_results/configs/export.json). Nothing is uploaded.
set -o pipefail
repo=/home/yhmin/ssu-amazon-topk-rec
cd $repo/runs/cf_candidate_upgrade/execution
run() { PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u $repo/scripts/dse_rerank.py "$@"; }
{ run release --case holdout && run prepare --case final \
  && run fit --case final mlp_a mlp_s1 mlp_s2 mlp_s3 mlp_s4 mlp_w1024_d25 mlp_wd_s1 mlp_wd_s2 mlp_wd_s3 mlp_wd_s4 \
  && run export --case final $repo/dse_results/configs/export.json && run release --case final; } 2>&1 | tee $repo/dse_results/logs/final.log
echo ${PIPESTATUS[0]} > $repo/dse_results/logs/final.exit

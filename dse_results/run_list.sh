#!/bin/bash
# plan/listwise-mlp.md: dev (frames and pointwise MLP scores already prepared), then holdout and final only while
# the gates pass. Nothing is uploaded.
set -o pipefail
repo=/home/yhmin/ssu-amazon-topk-rec
out=$repo/dse_results/list
mkdir -p "$out/logs"
cd $repo/runs/cf_candidate_upgrade/execution
py() { PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u "$@"; }
dse() { py $repo/scripts/dse_rerank.py "$@"; }
stk() { py $repo/scripts/stack_blend.py "$@"; }
lst() { py $repo/scripts/list_mlp.py "$@"; }
gate() { /home/yhmin/anaconda3/bin/python -c "import json,sys; sys.exit(0 if json.load(open('$out/$1.json')).get('$2') else 1)"; }
{
  stk scores --case dev && lst fit --case dev && lst dev && dse release --case dev || exit 1
  if ! gate dev gate1; then
    lst apply --case holdout; lst export && exit 1; echo "gate1 failed: export refused as required"; exit 0
  fi
  dse prepare --case holdout && stk scores --case holdout && lst fit --case holdout && lst apply --case holdout \
    && dse release --case holdout || exit 1
  if ! gate holdout gate2; then lst export && exit 1; echo "gate2 failed: export refused as required"; exit 0; fi
  dse prepare --case final && stk scores --case final && lst fit --case final && lst export && dse release --case final \
    || exit 1
  echo "exported"
} 2>&1 | tee "$out/logs/run.log"
echo "${PIPESTATUS[0]}" > "$out/logs/run.exit"

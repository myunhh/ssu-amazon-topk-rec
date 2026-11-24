#!/bin/bash
# plan/context-stack.md: dev cross-fit, then holdout and final only while the gates pass. Nothing is uploaded.
set -o pipefail
repo=/home/yhmin/ssu-amazon-topk-rec
out=$repo/dse_results/stack
mkdir -p "$out/logs"
cd $repo/runs/cf_candidate_upgrade/execution
dse() { PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u $repo/scripts/dse_rerank.py "$@"; }
stk() { PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u $repo/scripts/stack_blend.py "$@"; }
gate() { /home/yhmin/anaconda3/bin/python -c "import json,sys; sys.exit(0 if json.load(open('$out/$1.json')).get('$2') else 1)"; }
{
  dse release --case dev; dse prepare --case dev && stk scores --case dev && stk dev && dse release --case dev || exit 1
  if ! gate dev gate1; then stk apply --case holdout; echo "gate1 failed: stop"; exit 0; fi
  dse prepare --case holdout && stk scores --case holdout && stk apply --case holdout && dse release --case holdout || exit 1
  if ! gate holdout gate2; then echo "gate2 failed: stop"; exit 0; fi
  dse prepare --case final && stk scores --case final && stk export && dse release --case final || exit 1
  echo "exported"
} 2>&1 | tee "$out/logs/run.log"
echo "${PIPESTATUS[0]}" > "$out/logs/run.exit"

#!/bin/bash
# plan/near-exports-miss.md: five near-miss files on the final case (already prepared with both MLP score sets), the
# no-overwrite check, then the dev miss analysis. Nothing is uploaded.
set -o pipefail
repo=/home/yhmin/ssu-amazon-topk-rec
out=$repo/dse_results/miss
mkdir -p "$out/logs"
cd $repo/runs/cf_candidate_upgrade/execution
py() { PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u "$@"; }
dse() { py $repo/scripts/dse_rerank.py "$@"; }
stk() { py $repo/scripts/stack_blend.py "$@"; }
lst() { py $repo/scripts/list_mlp.py "$@"; }
near() { py $repo/scripts/near_export.py "$@"; }
{
  stk scores --case final && lst fit --case final && near export || exit 1
  sha256sum $repo/runs/dse_rerank/near_*_main.csv > "$out/near_after_export.sha256"
  if near export > "$out/logs/second_export.log" 2>&1; then echo "second export unexpectedly succeeded"; exit 1; fi
  grep -q "refusing to replace" "$out/logs/second_export.log" && sha256sum -c "$out/near_after_export.sha256" --quiet \
    && echo "AT-02: refused, hashes unchanged" || exit 1
  dse release --case final && dse prepare --case dev && stk scores --case dev && near miss && dse release --case dev \
    || exit 1
  echo "done"
} 2>&1 | tee "$out/logs/run.log"
echo "${PIPESTATUS[0]}" > "$out/logs/run.exit"

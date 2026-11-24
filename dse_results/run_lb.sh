#!/bin/bash
# plan/lb-probes.md: new MLP members and five Public probes on the final case (already prepared), the no-overwrite and
# hash checks, then dev numbers on a rebuilt dev case. Nothing is uploaded.
set -o pipefail
repo=/home/yhmin/ssu-amazon-topk-rec
out=$repo/dse_results/lb
mkdir -p "$out/logs"
cd $repo/runs/cf_candidate_upgrade/execution
py() { PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u "$@"; }
lb() { py $repo/scripts/lb_probe.py "$@"; }
scores() { py $repo/scripts/stack_blend.py scores --case "$1" && py $repo/scripts/list_mlp.py fit --case "$1" && lb scores --case "$1"; }
{
  scores final && lb export || exit 1
  if lb export > "$out/logs/second_export.log" 2>&1; then echo "second export unexpectedly succeeded"; exit 1; fi
  grep -q "refusing to replace" "$out/logs/second_export.log" || exit 1
  (cd $repo && sha256sum -c dse_results/stack/before.sha256 --quiet) || exit 1
  /home/yhmin/anaconda3/bin/python - "$repo" <<'PY' || exit 1
import glob, hashlib, json, sys
repo = sys.argv[1]
for receipt in glob.glob(f"{repo}/runs/dse_rerank/near_*_export.json") + glob.glob(f"{repo}/runs/dse_rerank/lb_*_export.json"):
    r = json.load(open(receipt))
    assert hashlib.sha256(open(f"{repo}/{r['file']}", "rb").read()).hexdigest() == r["csv_sha256"], receipt
print("AT-03: refused, near/lb receipts and before.sha256 match")
PY
  py $repo/scripts/dse_rerank.py release --case final || exit 1
  echo "probe files ready"
  py $repo/scripts/dse_rerank.py prepare --case dev && scores dev && lb dev \
    && (cd $repo && sha256sum -c dse_results/stack/before.sha256 --quiet) && echo "T3: before.sha256 OK" \
    && py $repo/scripts/dse_rerank.py release --case dev || exit 1
  echo "done"
} 2>&1 | tee "$out/logs/run.log"
echo "${PIPESTATUS[0]}" > "$out/logs/run.exit"

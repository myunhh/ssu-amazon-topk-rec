#!/bin/bash
# plan/lb-probes-2.md: round-2 Public probes on the final case, no-overwrite and hash checks from the repo root
# (including a snapshot of the round-1 records), then round-2 dev numbers on a rebuilt dev case. Nothing is uploaded.
set -o pipefail
repo=/home/yhmin/ssu-amazon-topk-rec
out=$repo/dse_results/lb2
mkdir -p "$out/logs"
cd $repo/runs/cf_candidate_upgrade/execution
py() { PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u "$@"; }
lb() { py $repo/scripts/lb_probe.py "$@" --round 2; }
scores() { py $repo/scripts/stack_blend.py scores --case "$1" && py $repo/scripts/list_mlp.py fit --case "$1"; }
hashes() {
  (cd $repo && sha256sum -c dse_results/stack/before.sha256 --quiet \
     && sha256sum -c dse_results/lb2/round1_records.sha256 --quiet) || return 1
  (cd $repo && /home/yhmin/anaconda3/bin/python - <<'PY')
import glob, hashlib, json
receipts = sorted(glob.glob("runs/dse_rerank/near_*_export.json") + glob.glob("runs/dse_rerank/lb_*_export.json"))
for receipt in receipts:
    r = json.load(open(receipt))
    assert hashlib.sha256(open(r["file"], "rb").read()).hexdigest() == r["csv_sha256"], receipt
print(f"hashes: before.sha256 and round-1 records OK, {len(receipts)} near/lb receipts match")
PY
}
{
  if [ ! -e "$out/round1_records.sha256" ]; then
    (cd $repo && sha256sum dse_results/lb/*.json dse_results/lb/*.jsonl runs/dse_rerank/lb_cmix*_export.json \
       > dse_results/lb2/round1_records.sha256) || exit 1
  fi
  scores final && lb export || exit 1
  if lb export > "$out/logs/second_export.log" 2>&1; then echo "second export unexpectedly succeeded"; exit 1; fi
  grep -q "refusing to replace" "$out/logs/second_export.log" && hashes || exit 1
  py $repo/scripts/dse_rerank.py release --case final || exit 1
  echo "probe files ready"
  py $repo/scripts/dse_rerank.py prepare --case dev && scores dev && lb dev && hashes \
    && py $repo/scripts/dse_rerank.py release --case dev || exit 1
  echo "done"
} 2>&1 | tee "$out/logs/run.log"
echo "${PIPESTATUS[0]}" > "$out/logs/run.exit"

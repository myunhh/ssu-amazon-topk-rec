#!/bin/bash
set -u -o pipefail
repo=/home/yhmin/ssu-amazon-topk-rec
out=$repo/dse_results/calib_blend
mkdir -p "$out/logs"
cd "$repo/runs/cf_candidate_upgrade/execution" || exit 1
py() { PYTHONPATH=$PWD:$repo/scripts /home/yhmin/anaconda3/bin/python -u "$@"; }
blend() { py "$repo/scripts/calib_blend.py" "$@"; }
prepare() {
  py "$repo/scripts/dse_rerank.py" prepare --case "$1" &&
  py "$repo/scripts/stack_blend.py" scores --case "$1" &&
  py "$repo/scripts/list_mlp.py" fit --case "$1"
}
space() {
  /home/yhmin/anaconda3/bin/python - <<'PY'
import shutil
for path, minimum in (("/home/yhmin/ssu-amazon-topk-rec", 1), ("/dev/shm", 40)):
    free = shutil.disk_usage(path).free / 2**30
    print(f"free {path}: {free:.2f} GiB; required {minimum} GiB")
    if free < minimum:
        raise SystemExit(f"insufficient free space: {path}; no data deleted")
PY
}
hashes() {
  (cd "$repo" && sha256sum -c dse_results/stack/before.sha256 --quiet &&
    sha256sum -c dse_results/lb2/round1_records.sha256 --quiet) || return 1
  (cd "$repo" && /home/yhmin/anaconda3/bin/python - <<'PY'
import hashlib, json
from pathlib import Path
receipts = [p for prefix in ("near", "lb", "pc", "cb")
            for p in Path("runs/dse_rerank").glob(f"{prefix}_*_export.json")]
for path in receipts:
    receipt = json.loads(path.read_text())
    assert hashlib.sha256(Path(receipt["file"]).read_bytes()).hexdigest() == receipt["csv_sha256"], path
print(f"hashes: before.sha256 and round1_records OK; {len(receipts)} CSV receipts match")
PY
  )
}
{
  for case in dev holdout; do
    space && prepare "$case" && blend evaluate --case "$case" || exit 1
    py "$repo/scripts/dse_rerank.py" release --case "$case" || exit 1
  done
  blend select || exit 1
  space && prepare final && blend export || exit 1
  if blend export > "$out/logs/second_export.log" 2>&1; then
    echo "second export unexpectedly succeeded"
    exit 1
  fi
  grep -q 'refusing to replace' "$out/logs/second_export.log" && hashes || exit 1
  py "$repo/scripts/dse_rerank.py" release --case final || exit 1
  echo done
} 2>&1 | tee "$out/logs/run.log"
status=${PIPESTATUS[0]}
printf '%s\n' "$status" > "$out/logs/run.exit"
exit "$status"

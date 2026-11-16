#!/usr/bin/env bash
# Server: upload what a finished run produced to release `gpu-results` of this repository, so it can be downloaded anywhere
# with `gh release download gpu-results`.
#   scripts/gpu_push_results.sh e1        # submissions/e1_rank111.csv, submissions/e1_rank411.csv + the run's JSON reports
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL="${1:?usage: gpu_push_results.sh LABEL}"
TAG=gpu-results
mkdir -p bundles
OUT="bundles/results-$LABEL.tar"
{
  find submissions -maxdepth 1 -type f -name "${LABEL}_rank*.csv" -print0
  find "runs/gpu_ladder/stack/$LABEL" -type f -name '*.json' -print0
  find runs/gpu_ladder -mindepth 3 -maxdepth 3 -type f \( -name receipt.json -o -name probe.json -o -name manifest.json \) -print0
} | COPYFILE_DISABLE=1 tar -cf "$OUT" --null -T -
gh release view "$TAG" >/dev/null 2>&1 || gh release create "$TAG" --title "GPU ladder results" \
  --notes "Submission CSVs and JSON reports produced on the server (tar of repo-relative paths)."
gh release upload "$TAG" "$OUT" --clobber
echo "uploaded $OUT -> release $TAG"

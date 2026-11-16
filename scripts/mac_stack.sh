#!/usr/bin/env bash
# Mac: re-fit the frozen reranker recipe (XGBoost bag3 + CatBoost1000, 50:50) with expert feature roots swapped in.
#   NOID=runs/gpu_ladder/gpu_noid_s5/features scripts/mac_stack.sh validate gpu_noid_s5
#   NOID=runs/gpu_ladder/gpu_noid_s5/features scripts/mac_stack.sh deploy   gpu_noid_s5   # only after validate passes its gates
# Feature roots default to the ones of submission 40/41; override any of GRAM / MI4 / NOID, append more with EXTRA="root1 root2".
# validate: train g1,g2,g3 -> predict s0, then paired comparison against the 101-feature main model (src.gpu.compare).
# deploy:   train s0,s1,s2 -> predict test, export the 1:1:1 CSV and the 4:1:1 CSV (submission 41 recipe) into submissions/.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:?usage: mac_stack.sh validate|deploy LABEL}"
LABEL="${2:?usage: mac_stack.sh validate|deploy LABEL}"
P=runs/leaderboard_push_20261114
PY=".venv/bin/python -u"
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export PYTHONPATH="$P/catboost/vendor:$PWD"

read -r -a ROOTS <<<"${GRAM:-$P/fashion/gram_features} $P/fashion/cross_features $P/launch/features \
${MI4:-$P/fashion/attention_mi4_id/features_seed0} ${NOID:-$P/fashion/attention_noid/features_seed0} ${EXTRA:-}"
GROUP="rich_temporal_preference_${LABEL}_virtual"
VARIANT="${LABEL}_50"
case "$MODE" in
  validate) FLAG="" ; SUB=validation ;;
  deploy) FLAG=--deployment ; SUB=deployment ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
CAT_DIR="$P/catboost_virtual/$LABEL/fashion_d6_it1000_seed0/$SUB"

# ${FLAG:+...} instead of an array: macOS ships bash 3.2, where "${EMPTY[@]}" is an unbound variable under `set -u`
$PY -m src.push_virtual --base-group rich_temporal_preference --roots "${ROOTS[@]}" --label "$LABEL" --seeds 0 1 2 ${FLAG:+"$FLAG"}
$PY -m src.push_cat_virtual --roots "${ROOTS[@]}" --label "$LABEL" --iterations 1000 --seed 0 ${FLAG:+"$FLAG"}
if [ "$MODE" = validate ]; then
  $PY -m src.push_blend_variant --variant "$VARIANT" --group "$GROUP" --cat-dir "$CAT_DIR" --iterations 1000 --fraction 0.5
  $PY -m src.gpu.compare --label "$LABEL" --variant "$VARIANT"
else
  $PY -m src.push_blend_variant --variant "$VARIANT" --group "$GROUP" --cat-dir "$CAT_DIR" --iterations 1000 --fraction 0.5 \
    --deployment --export
  $PY -m src.push_rank_release --release-dir "$P/model_blends/$VARIANT/${GROUP}_cat/deployment" --main-units 4
fi

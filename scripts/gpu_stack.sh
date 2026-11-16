#!/usr/bin/env bash
# Server: re-fit the reranker recipe of submissions 40/41 (XGBoost bag3 + CatBoost1000, 50:50) with expert features swapped in.
# Needs `scripts/gpu_setup.sh stack` first. Reranker fits use CPU; neural feature emission uses CUDA when available.
#   scripts/gpu_stack.sh control                                  # once: the unchanged 101-feature recipe, validation run
#   scripts/gpu_stack.sh control deploy                           # optional: the unchanged recipe re-fit on the server -> CSVs
#   NOID=gpu_noid_s5 MI4=gpu_mi4_s5 scripts/gpu_stack.sh validate e1   # emit g1 g2 g3 s0, fit, paired comparison against CONTROL
#   NOID=gpu_noid_s5 MI4=gpu_mi4_s5 scripts/gpu_stack.sh deploy e1     # only when validate printed "promote": true
# Env: NOID / MI4 = expert names under runs/gpu_ladder, GRAM = a Content-Gram root,
#      ORDERING = none (default), observed, or shuffled; CONTROL = reference label (default: control);
#      THREADS = CPU cores (default: all).
# validate: train g1,g2,g3 -> predict s0.  deploy: train s0,s1,s2 -> predict test, write submissions/<LABEL>_rank{111,411}.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -s)" = Linux ] || { echo "Run all reranker training on the Linux server, not the Mac." >&2; exit 2; }
MODE="${1:?usage: gpu_stack.sh control | validate LABEL | deploy LABEL}"
PY=".venv/bin/python -u"
CONTROL="${CONTROL:-control}"
THREADS="${THREADS:-$(nproc)}"
ORDERING="${ORDERING:-none}"
case "$ORDERING" in
  none | observed | shuffled) ;;
  *) echo "ORDERING must be none, observed, or shuffled" >&2; exit 2 ;;
esac

if [ "$MODE" = control ]; then
  [ -z "${NOID:-}${MI4:-}${GRAM:-}" ] && [ "$ORDERING" = none ] || {
    echo "control must use the unchanged recipe; unset NOID, MI4, GRAM and ORDERING" >&2; exit 2;
  }
  case "${2:-}" in
    "") $PY -m src.gpu.stack fit --label "$CONTROL" --threads "$THREADS" ;;
    deploy)
      $PY -m src.gpu.stack fit --label "$CONTROL" --threads "$THREADS" --deployment
      $PY -m src.gpu.stack export --label "$CONTROL"
      ;;
    *) echo "usage: gpu_stack.sh control [deploy]" >&2; exit 2 ;;
  esac
  exit 0
fi
LABEL="${2:?usage: gpu_stack.sh validate|deploy LABEL}"
case "$MODE" in
  validate) WORLDS="g1 g2 g3 s0"; FLAG="" ;;
  deploy) WORLDS="s0 s1 s2 test"; FLAG=--deployment ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
[ "$MODE" != deploy ] || [ "$ORDERING" != shuffled ] || {
  echo "shuffled ordering is a negative control, not a deployment recipe" >&2; exit 2;
}

OPTIONS=()
for PAIR in "noid=${NOID:-}" "mi4=${MI4:-}"; do
  EXPERT="${PAIR#*=}"
  [ -n "$EXPERT" ] || continue
  OPTIONS+=(--swap "${PAIR%%=*}=runs/gpu_ladder/$EXPERT/features")
done
[ -z "${GRAM:-}" ] || OPTIONS+=(--swap "gram=$GRAM")
[ "$ORDERING" = none ] || OPTIONS+=(--add "runs/gpu_ladder/ordering_$ORDERING")
[ "${#OPTIONS[@]}" -gt 0 ] || { echo "set NOID, MI4, GRAM or ORDERING; use 'control' for the unchanged recipe" >&2; exit 2; }

for EXPERT in "${NOID:-}" "${MI4:-}"; do
  [ -n "$EXPERT" ] || continue
  # shellcheck disable=SC2086
  $PY -m src.gpu.emit --expert "$EXPERT" --worlds $WORLDS
done
if [ "$ORDERING" != none ]; then
  # shellcheck disable=SC2086
  $PY -m src.gpu.ordering build --mode "$ORDERING" --worlds $WORLDS
fi
if [ "$MODE" = deploy ]; then
  $PY -m src.gpu.stack require-promotion --label "$LABEL" --control "$CONTROL" "${OPTIONS[@]}"
fi
$PY -m src.gpu.stack fit --label "$LABEL" --threads "$THREADS" "${OPTIONS[@]}" ${FLAG:+"$FLAG"}
if [ "$MODE" = validate ]; then
  $PY -m src.gpu.stack compare --label "$LABEL" --control "$CONTROL"
else
  $PY -m src.gpu.stack export --label "$LABEL"
fi

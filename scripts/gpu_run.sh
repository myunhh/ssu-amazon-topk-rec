#!/usr/bin/env bash
# GPU box: one ladder rung per call. Seeds run as parallel processes (each < 2GB VRAM; the trainer is CPU-bound),
# then one sequential pass rebuilds the receipts. Logs: runs/gpu_ladder/logs/.
#   scripts/gpu_run.sh e1                  # gpu_noid_s5 + gpu_mi4_s5, 5 seeds, 7 worlds
#   scripts/gpu_run.sh e1-long 40          # gpu_noid_long_e40 on s0 s1 only (pick 40 vs 80 by the report, then:)
#   scripts/gpu_run.sh e1-long 80 all      #   ... the chosen budget on all 7 worlds
#   scripts/gpu_run.sh e2-encode           # Qwen3-Embedding-8B text + SigLIP2-so400m image embeddings
#   scripts/gpu_run.sh e2 qwen|so400m|both [all]   # NoID arm on the new embeddings: s0 s1 first, `all` = 7 worlds
#   scripts/gpu_run.sh e3-cache            # FashionSigLIP token cache (5.9GB)
#   scripts/gpu_run.sh e3 EPOCHS [all]     # fine-tune arm gpu_noid_ft_e<EPOCHS>, 3 seeds, warm start from gpu_noid_s5
# Env: SEEDS="0 1 2 3 4"  THREADS=4 (torch threads per process)
#      e3 only: FT_SEEDS="0 1 2"; if the VRAM guard trips: FT_TOKENS_ON_CPU=1 (same expert name) and/or
#      FT_GRAD_ITEMS=384 (a different recipe, so the expert becomes gpu_noid_ft_e<EPOCHS>_g384)
set -euo pipefail
cd "$(dirname "$0")/.."
[ "$(uname -s)" = Linux ] || { echo "Run this training command on the Linux GPU server, not the Mac." >&2; exit 2; }
RUNG="${1:?usage: gpu_run.sh e1|e1-long|e2-encode|e2|e3-cache|e3 ...}"
[ -n "${CONDA_PREFIX:-}" ] || { echo "Activate a Conda environment before running this command." >&2; exit 2; }
PY="$CONDA_PREFIX/bin/python"
[ -x "$PY" ] || { echo "Conda Python is not executable: $PY" >&2; exit 2; }
"$PY" -u -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else "CUDA is required; CPU/MPS fallback is disabled in the server workflow")'
LOG=runs/gpu_ladder/logs
ALL="s0 s1 s2 g1 g2 g3 test"
GATE="s0 s1"
SEEDS="${SEEDS:-0 1 2 3 4}"
export OMP_NUM_THREADS="${THREADS:-4}"
F=runs/leaderboard_push_20261114/fashion/item_fashion_siglip.npy
mkdir -p "$LOG"

parallel_seeds() {  # MODULE EXPERT "WORLDS" "SEEDS" [extra args...]
  local MODULE=$1 NAME=$2 WORLDS=$3 LIST=$4 PIDS=() FAILED=0 S PID
  shift 4
  for S in $LIST; do
    # shellcheck disable=SC2086
    "$PY" -u -m "$MODULE" --expert "$NAME" --worlds $WORLDS --seeds "$S" "$@" >"$LOG/${NAME}_seed$S.log" 2>&1 &
    PIDS+=($!)
  done
  for PID in "${PIDS[@]}"; do wait "$PID" || FAILED=1; done  # wait for every seed so a failure leaves no orphan
  [ "$FAILED" = 0 ] || { echo "a seed process of $NAME failed; see $LOG/${NAME}_seed*.log" >&2; exit 1; }
  # shellcheck disable=SC2086
  "$PY" -u -m "$MODULE" --expert "$NAME" --worlds $WORLDS --seeds $LIST "$@" | tee "$LOG/${NAME}_receipts.log"
}

case "$RUNG" in
  e1)
    parallel_seeds src.gpu.train_frozen gpu_noid_s5 "$ALL" "$SEEDS"
    parallel_seeds src.gpu.train_frozen gpu_mi4_s5 "$ALL" "$SEEDS"
    ;;
  e1-long)
    EPOCHS="${2:?epochs: 40 or 80}"
    [ "${3:-}" = all ] && WORLDS="$ALL" || WORLDS="$GATE"
    parallel_seeds src.gpu.train_frozen "gpu_noid_long_e$EPOCHS" "$WORLDS" "$SEEDS" --arch noid --schedule cosine_ema --epochs "$EPOCHS"
    ;;
  e2-encode)
    "$PY" -u -m src.gpu.encode_text --model Qwen/Qwen3-Embedding-8B --revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af \
      --name qwen3_8b --dim 1024 --batch 8 | tee "$LOG/encode_text_qwen3_8b.log"
    "$PY" -u -m src.gpu.encode_image --model google/siglip2-so400m-patch14-384 --revision e8e487298228002f3d8a82e0cd5c8ea9c567f57f \
      --name siglip2_so400m --batch 64 | tee "$LOG/encode_image_siglip2_so400m.log"
    ;;
  e2)
    ARM="${2:?arm: qwen|so400m|both}"
    [ "${3:-}" = all ] && WORLDS="$ALL" || WORLDS="$GATE"
    TEXT=artifacts/item_bge_large_rich.npy; IMAGES=("$F")
    case "$ARM" in
      qwen) TEXT=artifacts/gpu/item_text_qwen3_8b.npy ;;
      so400m) IMAGES+=(artifacts/gpu/item_image_siglip2_so400m.npy) ;;
      both) TEXT=artifacts/gpu/item_text_qwen3_8b.npy; IMAGES+=(artifacts/gpu/item_image_siglip2_so400m.npy) ;;
      *) echo "unknown arm: $ARM" >&2; exit 2 ;;
    esac
    parallel_seeds src.gpu.train_frozen "gpu_noid_$ARM" "$WORLDS" "$SEEDS" --arch noid --epochs 29 --text "$TEXT" --image "${IMAGES[@]}"
    ;;
  e3-cache)
    "$PY" -u -m src.gpu.token_cache | tee "$LOG/token_cache.log"
    ;;
  e3)
    EPOCHS="${2:?epochs (<= 8)}"
    [ "${3:-}" = all ] && WORLDS="$ALL" || WORLDS="$GATE"
    GRAD="${FT_GRAD_ITEMS:-512}"
    NAME="gpu_noid_ft_e$EPOCHS"
    [ "$GRAD" = 512 ] || NAME="${NAME}_g$GRAD"
    CPU_TOKENS=""
    [ -z "${FT_TOKENS_ON_CPU:-}" ] || CPU_TOKENS=--tokens-on-cpu
    for S in ${FT_SEEDS:-0 1 2}; do  # sequential: one fine-tune process uses most of the 24GB
      # shellcheck disable=SC2086
      "$PY" -u -m src.gpu.train_ft --expert "$NAME" --init gpu_noid_s5 --worlds $WORLDS --seeds "$S" --epochs "$EPOCHS" \
        --grad-items "$GRAD" --eval-every 1 ${CPU_TOKENS:+"$CPU_TOKENS"} 2>&1 | tee "$LOG/${NAME}_seed$S.log"
    done
    ;;
  *) echo "unknown rung: $RUNG" >&2; exit 2 ;;
esac
case "$RUNG" in
  e2-encode | e3-cache) ;;
  # shellcheck disable=SC2086
  e3) "$PY" -u -m src.gpu.report --baseline gpu_noid_s5 --seeds ${FT_SEEDS:-0 1 2} ;;
  *) "$PY" -u -m src.gpu.report --baseline gpu_noid_s5 ;;
esac

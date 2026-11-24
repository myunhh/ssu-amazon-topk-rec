#!/usr/bin/env bash
# Runs the frozen-prompt LLM arms in plan order; each step logs to runs/stream_llm/llm/<step>.log.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${CONDA_PREFIX:-/home/yhmin/anaconda3}/bin/python"
LOG=runs/stream_llm/llm
mkdir -p "$LOG"
step() {
  local name=$1; shift
  echo "== $(date -Is) $name"
  "$PY" -m src.stream_llm "$@" > "$LOG/$name.log" 2>&1
  tail -n 3 "$LOG/$name.log"
}
[[ -f "$LOG/zeroshot.npz" ]] || step zeroshot eval --arm zeroshot
[[ -f "$LOG/adapter/adapter_config.json" ]] || step train train
[[ -f "$LOG/lora.npz" ]] || step lora eval --arm lora
[[ -f "$LOG/lora_nohist.npz" ]] || step lora_nohist eval --arm lora_nohist
step report report
echo "== $(date -Is) done"

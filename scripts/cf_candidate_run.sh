#!/usr/bin/env bash
set -euo pipefail
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="$REPO/runs/cf_candidate_upgrade"
SESSION="cf-candidate-upgrade"
PYTHON="${CONDA_PREFIX:-/home/yhmin/anaconda3}/bin/python"
cd "$REPO"
case "${1:-start}" in
  start)
    [[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
    command -v tmux >/dev/null
    mkdir -p "$ROOT"
    exec 9>"$ROOT/launch.lock"
    flock -n 9 || { echo "Another launcher is active" >&2; exit 2; }
    if tmux has-session -t "$SESSION" 2>/dev/null; then
      if [[ "$(tmux display-message -p -t "$SESSION:0.0" '#{pane_dead}')" == 1 ]]; then
        tmux kill-session -t "$SESSION"
      else
        echo "Already running: $SESSION" >&2
        exit 2
      fi
    fi
    printf -v WORKER '%q _worker' "$REPO/scripts/cf_candidate_run.sh"
    tmux new-session -d -s "$SESSION" -c "$REPO" "$WORKER" \; set-option -t "$SESSION" remain-on-exit on 9>&-
    echo "Started detached tmux session: $SESSION"
    echo "Log: $ROOT/run.log"
    ;;
  _worker)
    export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
    finish() {
      code=$?
      printf '%s\n' "$code" >"$ROOT/exit_code.partial"
      mv "$ROOT/exit_code.partial" "$ROOT/exit_code"
      tmux wait-for -S cf-candidate-complete || true
      exit "$code"
    }
    trap finish EXIT
    "$PYTHON" -u -m src.gpu.candidate_upgrade run --root "$ROOT" 2>&1 | tee -a "$ROOT/run.log"
    ;;
  status)
    tmux list-panes -t "$SESSION" -F 'session=#{session_name} attached=#{session_attached} pid=#{pane_pid} dead=#{pane_dead} exit=#{pane_dead_status}' 2>/dev/null || true
    [[ ! -f "$ROOT/status.json" ]] || cat "$ROOT/status.json"
    ;;
  --help|-h)
    echo "Usage: scripts/cf_candidate_run.sh [start|status]"
    echo "start resumes the same frozen experiment in detached tmux; no upload or baseline overwrite."
    ;;
  *) echo "Unknown command: $1" >&2; exit 2 ;;
esac

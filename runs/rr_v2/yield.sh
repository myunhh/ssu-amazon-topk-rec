#!/bin/zsh
# Pause src.rr_v2 jobs while any memory-heavy src.mi_pipeline eval runs (machine is 16 GB); resume otherwise.
state=""
while true; do
  mine=$(pgrep -f "src\.rr_v2")
  if pgrep -f "src\.mi_pipeline eval" >/dev/null; then new=paused; sig=STOP; else new=running; sig=CONT; fi
  [ -n "$mine" ] && kill -$sig ${=mine} 2>/dev/null
  if [ "$new" != "$state" ]; then echo "$(date '+%H:%M:%S') rr_v2 $new"; state=$new; fi
  sleep 20
done

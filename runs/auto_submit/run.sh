#!/bin/zsh
# Waits for runs/auto_submit/d5L.sh to finish, then gate -> test twin -> CSVs -> validate -> Kaggle submit -> poll LB.
cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
while pgrep -f "auto_submit/d5L.sh" >/dev/null; do sleep 60; done
if ! grep -q D5L_DONE runs/rr_v2/d5L.log; then echo "$(date) d5L failed; see runs/rr_v2/d5L.log"; exit 1; fi
.venv/bin/python -u runs/auto_submit/auto31.py
echo "$(date) AUTO_DONE rc=$?"

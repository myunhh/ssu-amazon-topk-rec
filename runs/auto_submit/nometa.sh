#!/bin/zsh
cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
.venv/bin/python -u -m src.rr_v2 train --cfgs x_d5N --seeds 0 1 2 && \
.venv/bin/python -u -m src.rr_v2 eval --cfgs x_d5N --seeds 0 1 2 && \
.venv/bin/python -u runs/auto_submit/probe_nometa.py
echo "NOMETA_EXIT $?"

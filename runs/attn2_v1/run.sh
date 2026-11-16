#!/bin/zsh
# usage: runs/attn2_v1/run.sh <logname> <module> <args...>
cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
log=$1; shift
exec .venv/bin/python -u -m "$@" > runs/attn2_v1/$log.log 2>&1

cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
.venv/bin/python -u -m src.sim_deploy build --j 1 && .venv/bin/python -u -m src.sim_deploy build --j 2

cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
while pgrep -f cpu3.sh >/dev/null; do sleep 10; done
.venv/bin/python -u -m src.sim_deploy A --J 2
.venv/bin/python -u -m src.sim_deploy B --J 2
.venv/bin/python -u -m src.sim_deploy C2 --J 2
.venv/bin/python -u -m src.sim_deploy AB --J 2

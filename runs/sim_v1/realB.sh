cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
.venv/bin/python -u -c "from src import sim_deploy as S; S.real_B('rank'); S.real_B('prob')"

cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
.venv/bin/python -u -c "
from src import sim_deploy as S
S.run_A(1, 'A_J1', note='A with G_1 only')
S.run_A(1, 'C2_count0.8_J1', transform=S.count_rescale(), note='J1 A + count features x0.8')
S.run_A(1, 'C1_qmap_J1', transform=S.quantile_map('s0', ['g1']), note='J1 A + quantile map s0->G')
"

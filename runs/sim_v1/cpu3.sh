cd /Users/myunhh/orca/workspaces/DataScience
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.13/site-packages/torch/lib"
.venv/bin/python -u -c "
from src import sim_deploy as S
F=S.FEATS
S.run_A(1, 'C2pop_J1', transform=S.count_rescale(0.8, {'item_logpop':'log1p'}), note='J1 A + item_logpop count x0.8 only')
S.run_A(1, 'C2user_J1', transform=S.count_rescale(0.8, {'user_len':'lin','ease_npos':'lin','cg_npos':'lin'}), note='J1 A + user_len/npos x0.8 only')
S.run_A(1, 'C2all_J1', transform=S.count_rescale(0.8, {**S.COUNT_COLS,'ease_neg':'lin','cg_neg':'lin'}), note='J1 A + counts and history sums (ease_neg, cg_neg) x0.8')
S.run_A(1, 'C3_drop_poplen_J1', cols=[c for c,f in enumerate(F) if f not in ('user_len','item_logpop')], note='J1 A without user_len, item_logpop')
"

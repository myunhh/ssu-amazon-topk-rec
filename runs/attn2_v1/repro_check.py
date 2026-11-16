import numpy as np
from src import attn2_rerank as A, boost_cv as B
fold, s = 0, 0
Xs, ys = [], []
for f in ["s0", "s1", "s2"]:
    m = np.load(A.fdir(f) / "user.npy") % 2 != fold
    Xs.append(A.load_X(f, [])[m]); ys.append(np.load(A.fdir(f) / "label.npy")[m])
X, y = np.concatenate(Xs), np.concatenate(ys)
u0 = np.load(A.fdir("s0") / "user.npy")
p = B.fit_xgb(X, y, np.ascontiguousarray(A.load_X("s0", [])[u0 % 2 == fold]), s, {"learner": "xgb"})
ref = np.load("runs/boost_v1/preds/aug_1_2_xgb_fold0_seed0.npy")
print("max abs diff", np.abs(p - ref).max(), "corr", np.corrcoef(p, ref)[0, 1])

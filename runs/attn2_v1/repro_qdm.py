import numpy as np, xgboost as xgb, time
from src import attn2_rerank as A
fold, s = 0, 0
t0 = time.time()
Xs, ys = [], []
for f in ["s0", "s1", "s2"]:
    m = np.load(A.fdir(f) / "user.npy") % 2 != fold
    Xs.append(A.load_X(f, [])[m]); ys.append(np.load(A.fdir(f) / "label.npy")[m])
X, y = np.concatenate(Xs), np.concatenate(ys); del Xs
d = xgb.QuantileDMatrix(X, y, max_bin=255); del X
u0 = np.load(A.fdir("s0") / "user.npy")
p = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 5, "eta": 0.05, "subsample": 0.8,
     "colsample_bytree": 0.8, "min_child_weight": 5.0, "lambda": 10.0, "max_bin": 255, "nthread": 8, "seed": s}
pr = xgb.train(p, d, 500).inplace_predict(np.ascontiguousarray(A.load_X("s0", [])[u0 % 2 == fold]))
ref = np.load("runs/boost_v1/preds/aug_1_2_xgb_fold0_seed0.npy")
print("max abs diff", np.abs(pr - ref).max(), "corr", np.corrcoef(pr, ref)[0, 1], "sec", time.time() - t0)

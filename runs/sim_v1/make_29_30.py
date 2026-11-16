"""29 = submission 26's saved models on the test frame with count features x0.8.
30 = submission 27's three-bag rank blend, every member scored on the same rescaled test frame."""
import json, numpy as np, pandas as pd, xgboost as xgb
from pathlib import Path
from src import sim_deploy as SD, attn2_rerank as A2, boost_cv as B

SIM = SD.SIM
X = np.asarray(A2.load_X("test", []), dtype=np.float32)
u = np.load(A2.fdir("test") / "user.npy"); it = np.load(A2.fdir("test") / "item.npy")
extra = np.stack([np.load(A2.fdir("test") / f"{c}.npy") for c in ("z_rt", "rank_rt")], 1).astype(np.float32)

def bag(paths, Z):
    out = []
    for p in paths:
        m = xgb.Booster(); m.load_model(str(p)); out.append(m.inplace_predict(Z))
    return np.mean(out, 0)

M26 = [B.OUT / f"test_model_xgb_k1_2_seed{s}.json" for s in range(3)]
M123 = [A2.OUT / f"test_model_aug123_seed{s}.json" for s in range(3)]
MRT = [A2.OUT / f"test_model_aug12_rt_seed{s}.json" for s in range(3)]

# reproduction checks with the untransformed frame
chk = {"sub26": float(np.abs(bag(M26, X) - np.load(A2.OUT / "test_raw_sub26.npy")).max()),
       "aug123": float(np.abs(bag(M123, X) - np.load(A2.OUT / "test_raw_aug123.npy")).max()),
       "aug12_rt": float(np.abs(bag(MRT, np.concatenate([X, extra], 1)) - np.load(A2.OUT / "test_raw_aug12_rt.npy")).max())}
print(json.dumps({"repro_max_abs_diff": chk}), flush=True)
assert max(chk.values()) < 1e-6

Xs = SD.count_rescale(0.8)(X)
changed = [SD.FEATS[c] for c in range(X.shape[1]) if not np.array_equal(X[:, c], Xs[:, c], equal_nan=True)]
print(json.dumps({"changed_cols": changed}), flush=True)
r26, r123, rrt = bag(M26, Xs), bag(M123, Xs), bag(MRT, np.concatenate([Xs, extra], 1))
for n, r in (("sub26", r26), ("aug123", r123), ("aug12_rt", rrt)):
    np.save(SIM / f"test_raw_count0.8_{n}.npy", r)

SD.write_rows(pd.DataFrame({"user": u, "item": it, "score": r26}),
              "submissions/29_rerank_aug3split_xgb_count0.8_calib0.15_edge1.5.csv")
ranks = [pd.Series(r).groupby(u).rank(pct=True).to_numpy() for r in (r26, r123, rrt)]
avg = sum(ranks) / 3
blend = np.sort(r26)[np.argsort(np.argsort(avg, kind="stable"), kind="stable")]  # same mapping as A2.submit_blend
SD.write_rows(pd.DataFrame({"user": u, "item": it, "score": blend}),
              "submissions/30_rerank_blend3_count0.8_calib0.15_edge1.5.csv")

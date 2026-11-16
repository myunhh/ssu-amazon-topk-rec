"""Rebuild 29/30 with an edge ratio consistent with rescaled counts:
ratio[t] = E_test[hidden | t] / E_local[hold | fit count = 0.8 t] / 1.25 for t < 15 (clipped to [1, 3]), exponent 1.5."""
import json, numpy as np, pandas as pd
from pathlib import Path
from scipy.stats import binom
from src import sim_deploy as SD, attn2_rerank as A2, boost_cv as B, rerank as R
from src.data import load_train, load_test_users, N_ITEMS

full = load_train(); tr, va = B.split0()
t = np.bincount(full.item_id, minlength=N_ITEMS); ht = np.bincount(t); ts = np.flatnonzero(ht)
M = np.arange(15, 6000); L = binom.pmf(ts[:, None], M[None, :], 0.8); pi = np.full(len(M), 1 / len(M))
for _ in range(300):
    post = L * pi; post /= post.sum(1, keepdims=True) + 1e-300; pi = (ht[ts][:, None] * post).sum(0); pi /= pi.sum()
post = L * pi; post /= post.sum(1, keepdims=True)
e_test = dict(zip(ts, (post * (M[None, :] - ts[:, None])).sum(1)))
e_loc = pd.Series(np.bincount(va.item_id, minlength=N_ITEMS)).groupby(np.bincount(tr.item_id, minlength=N_ITEMS)).mean()
ratio = np.ones(t.max() + 1)
for c in range(t.min(), 15):
    x = 0.8 * c; lo, hi = int(np.floor(x)), int(np.ceil(x))
    ratio[c] = np.clip(e_test[c] / (e_loc[lo] + (e_loc[hi] - e_loc[lo]) * (x - lo)) / 1.25, 1.0, 3.0)
print(json.dumps({"edge_ratio_cons": {int(c): round(float(ratio[c]), 3) for c in range(t.min(), 16)}}), flush=True)
boost = (ratio ** 1.5)[t]

u = np.load(A2.fdir("test") / "user.npy"); it = np.load(A2.fdir("test") / "item.npy").astype(np.int64)
def write(score, out):
    assert not Path(out).exists()
    rr = R.calibrate(score.astype(np.float64), it, 0.25 * np.bincount(full.item_id, minlength=N_ITEMS), 0.15) * boost[it]
    d = pd.DataFrame({"user": u, "item": it, "rr": rr})
    top = d.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    rec = top.groupby("user")["item"].apply(lambda s: " ".join(map(str, s)))
    users = load_test_users(); assert rec.reindex(users).notna().all()
    pd.DataFrame({"user_id": users, "item_id": rec.reindex(users).to_numpy()}).to_csv(out, index=False)
    print(json.dumps({"wrote": out}), flush=True)
r26, r123, rrt = (np.load(SD.SIM / f"test_raw_count0.8_{n}.npy") for n in ("sub26", "aug123", "aug12_rt"))
write(r26, "submissions/29_rerank_aug3split_xgb_countfix0.8_calib0.15_edgecons1.5.csv")
avg = sum(pd.Series(r).groupby(u).rank(pct=True).to_numpy() for r in (r26, r123, rrt)) / 3
write(np.sort(r26)[np.argsort(np.argsort(avg, kind="stable"), kind="stable")],
      "submissions/30_rerank_blend3_countfix0.8_calib0.15_edgecons1.5.csv")

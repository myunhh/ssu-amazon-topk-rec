"""Does the count-rescale gain survive when the simulated deployment also gets an edge boost (as the real one does)?
Sim analog of rerank.edge_ratio: raw counts >= 15, tr0 keeps 0.64 of raw, va0 = 0.16 of raw (no va0 labels used)."""
import json, numpy as np, pandas as pd
from scipy.stats import binom
from src import sim_deploy as SD, boost_cv as B, rerank as R
from src.data import N_ITEMS

tr0, va0 = B.split0()
tr1, va1 = SD.inner_split(1)
t = np.bincount(tr0.item_id, minlength=N_ITEMS)
ht = np.bincount(t); ts = np.flatnonzero(ht)
M = np.arange(15, 8000)
L = binom.pmf(ts[:, None], M[None, :], 0.64)
pi = np.full(len(M), 1 / len(M))
for _ in range(300):
    post = L * pi; post /= post.sum(1, keepdims=True) + 1e-300
    pi = (ht[ts][:, None] * post).sum(0); pi /= pi.sum()
post = L * pi; post /= post.sum(1, keepdims=True)
e_out = pd.Series((post * (M[None, :] - ts[:, None])).sum(1) * (0.16 / 0.36), index=ts)   # E[va0 | tr0 count]
fit_c = np.bincount(tr1.item_id, minlength=N_ITEMS); hold_c = np.bincount(va1.item_id, minlength=N_ITEMS)
e_in = pd.Series(hold_c).groupby(fit_c).mean()                                              # E[va01 | tr01 count]
emp = pd.Series(np.bincount(va0.item_id, minlength=N_ITEMS)).groupby(t).mean()              # truth, for display only
def ratio(scale):
    r = np.ones(t.max() + 1)
    for c in range(t.min(), 13):
        x = c * scale
        lo, hi = int(np.floor(x)), int(np.ceil(x))
        if lo in e_in.index and hi in e_in.index and c in e_out.index:
            el = e_in[lo] + (e_in[hi] - e_in[lo]) * (x - lo)
            r[c] = e_out[c] / el
    return r
r_plain = np.clip(ratio(1.0), 1.0, 3.0)
r_cons = ratio(0.8); base = 1.25                      # with rescaled inputs every item's ratio is ~1.25; keep only the excess
r_cons = np.clip(np.where(np.arange(len(r_cons)) < 13, r_cons / base, 1.0), 1.0, 3.0)
print(pd.DataFrame({"n_items": pd.Series(ht[ts], index=ts), "E_out_EM": e_out, "E_out_true": emp, "E_in": e_in,
                    "ratio_plain": pd.Series(r_plain[ts], index=ts), "ratio_cons": pd.Series(r_cons[ts], index=ts)}).loc[:16].round(3).to_string())

ev = SD.outer_eval(); u, i, y = SD.s0_frame(); den = ev["den"]
def hits(name, boost):
    raw = np.load(SD.SIM / f"{name}_raw.npy")
    rr = R.calibrate(raw, i.astype(np.int64), ev["expected"], 0.15) * boost[t[i]]
    d = pd.DataFrame({"user": u, "rr": rr, "label": y})
    top = d.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    return top.groupby("user")["label"].sum().reindex(range(len(den)), fill_value=0).to_numpy()
out = {}
for A, C in (("A_J1", "C2_count0.8_J1"), ("R_A", "C2_count0.8_J2")):
    for e in (0.0, 1.0, 1.5):
        ha = hits(A, r_plain ** e)
        for tag, rc in (("plain", r_plain), ("cons", r_cons)):
            hc = hits(C, rc ** e)
            c = B.compare(hc, ha, den)
            out[f"{C}|edge{e}|{tag} vs {A}|edge{e}"] = {"A": round(ha.sum() / den.sum(), 6), "C2": round(c["cv"], 6), "extra_hits": c["extra_hits"],
                                                         "delta": round(c["delta"], 5), "ci95": [round(x, 5) for x in c["ci95"]],
                                                         "folds": [round(c["fold0_delta"], 5), round(c["fold1_delta"], 5)]}
            print(json.dumps({list(out)[-1]: out[list(out)[-1]]}), flush=True)
json.dump(out, open(SD.SIM / "edge_check.json", "w"), indent=1)

"""Train the J=3 deployment model once (models saved), then score the split-0 frame under several apply-time transforms:
count factor sweep, and count 0.8 + quantile mapping of the EASE/CG-contribution or episode-score feature groups."""
import gc, json, time, numpy as np, xgboost as xgb
from src import sim_deploy as SD, boost_cv as B

F = SD.FEATS
MD = SD.SIM / "sweep_models"; MD.mkdir(exist_ok=True)
paths = [MD / f"J3_seed{s}.json" for s in range(3)]
if not all(p.exists() for p in paths):
    keys = SD.J_list(3); n = [len(SD.arr(k, "user")) for k in keys]
    X = np.empty((sum(n), len(F)), np.float32); y = np.empty(sum(n), np.float32); pos = 0
    for k, c in zip(keys, n):
        X[pos:pos + c] = SD.Xof(k); y[pos:pos + c] = SD.arr(k, "label"); pos += c; gc.collect()
    d = xgb.QuantileDMatrix(X, y, max_bin=255); del X; gc.collect()
    for s, p in enumerate(paths):
        if not p.exists():
            t0 = time.monotonic(); xgb.train({**SD.XGB_PARAMS, "seed": s}, d, 500).save_model(str(p))
            print(json.dumps({"model": s, "sec": round(time.monotonic() - t0)}), flush=True)
    del d; gc.collect()
models = []
for p in paths:
    m = xgb.Booster(); m.load_model(str(p)); models.append(m)

u, i, y = SD.s0_frame(); ev = SD.outer_eval(); den = ev["den"]
X0 = np.asarray(SD.Xof("s0"))
qm = SD.quantile_map("s0", SD.J_list(3))
grp = {"easecg": [c for c, f in enumerate(F) if (f.startswith("ease_") or f.startswith("cg_")) and not f.endswith("npos")],
       "episode": [c for c, f in enumerate(F) if f.startswith("z_ep") or f == "z_episode"]}
print(json.dumps({g: [F[c] for c in cs] for g, cs in grp.items()}), flush=True)
def partial_qmap(X, cols):
    Q = qm(X[:, :]) ; X = X.copy(); X[:, cols] = Q[:, cols]; return X
variants = {f"count{f}": (lambda X, f=f: SD.count_rescale(f)(X)) for f in (0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0)}
variants["count0.8+qmap_easecg"] = lambda X: partial_qmap(SD.count_rescale(0.8)(X), grp["easecg"])
variants["count0.8+qmap_episode"] = lambda X: partial_qmap(SD.count_rescale(0.8)(X), grp["episode"])
ref = {"R_A_J3": np.load(SD.SIM / "R_A_J3_hits.npy"), "C2_count0.8_J3": np.load(SD.SIM / "C2_count0.8_J3_hits.npy")}
out = {}
for name, tf in variants.items():
    Xt = np.ascontiguousarray(tf(X0))
    raw = np.mean([m.inplace_predict(Xt) for m in models], 0); del Xt
    h = SD.hits_world(u, i, y, raw, ev["expected"])
    r = {"recall": round(float(h.sum() / den.sum()), 6), "hits": int(h.sum())}
    for k, b in ref.items():
        c = B.compare(h, b, den)
        r[f"vs_{k}"] = {"extra_hits": c["extra_hits"], "delta": round(c["delta"], 5), "ci95": [round(x, 5) for x in c["ci95"]],
                        "folds": [round(c["fold0_delta"], 5), round(c["fold1_delta"], 5)]}
    out[name] = r; print(json.dumps({name: r}), flush=True)
    json.dump(out, open(SD.SIM / "sweep_factor.json", "w"), indent=1)

"""Reranker-capacity experiments on the same 45 base features, scored with the CLEAN deployment-A protocol.

Protocol (src/sim_deploy.run_A, "deployment A"): train on ALL rows of the inner frames G_1..G_3
(runs/sim_v1/inner{1,2,3}: features from tr0j components, labels from va0j; nothing touches va0), predict the split-0
frame runs/attn2_v1/frames/s0 for all users, score calibration 0.15 micro Recall@20 against va0
(sim_deploy.hits_world / outer_eval). Every booster is scored twice: raw s0 features ("nofix") and with the count fix
(sim_deploy.count_rescale(0.8) applied to the s0 features at apply time, "cf"). Intermediate iteration counts of the
same booster are scored for free via iteration_range / num_iteration.

The augmented 2-fold CV of src/attn2_rerank.cv_aug is NOT used: its split-1/2 components were fitted on data that
contains split-0's held-out interactions (contaminated).

Predictions are cached per (config, seed, iteration, fix) under runs/rr_v2/preds; results in runs/rr_v2/result.json.

Commands
  train    --cfgs x_ref x_d6 ... [--seeds 0]
  eval     --cfgs ... [--seeds 0 1 2] [--its ...]
  cascade  --cfg1 x_d7 --it1 1100 --k 60 --cfg2 x_ref --its 300 500
  blend    --name ... --members ... [--weights ...]
  test     --cfgs x_d7 --its 1100 --frames s0 s1 s2 --seeds 0 1 2 --tag ...   -> runs/rr_v2/test_raw_{,count0.8_}<tag>.npy
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from src import attn2_rerank as A
from src import boost_cv as B
from src import sim_deploy as S

OUT: Final = Path("runs/rr_v2")
PRED: Final = OUT / "preds"
MODELS: Final = OUT / "models"
GTRAIN: Final = ["g1", "g2", "g3"]
FIXES: Final = ("nofix", "cf")

XGB_BASE: Final = dict(S.XGB_PARAMS)  # submission-26 params (depth 5, eta 0.05, mcw 5, lambda 10, sub/col 0.8)
LGB_BASE: Final = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 63, "min_data_in_leaf": 500,
                   "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "max_bin": 255,
                   "num_threads": 8, "verbose": -1, "feature_pre_filter": False}
LONG: Final = [300, 500, 800, 1100, 1300, 1500]
RANK_CK: Final = [200, 400, 600, 800, 1000, 1250, 1500]
CONFIGS: Final = {
    "x_ref": {"learner": "xgb", "rounds": 500, "ckpts": [300, 400, 500]},  # = sim_v1 R_A_J3 / C2_count0.8_J3
    "x_d6": {"learner": "xgb", "max_depth": 6, "rounds": 800, "ckpts": [300, 500, 650, 800]},
    "x_d7": {"learner": "xgb", "max_depth": 7, "eta": 0.03, "min_child_weight": 20.0, "rounds": 1500, "ckpts": LONG},
    "x_d8": {"learner": "xgb", "max_depth": 8, "eta": 0.03, "min_child_weight": 50.0, "colsample_bytree": 0.6,
             "rounds": 1500, "ckpts": LONG},
    "x_d5s": {"learner": "xgb", "eta": 0.02, "rounds": 1500, "ckpts": LONG},
    # x_d5s was still rising at 1500 (2026-11-13): same params, longer horizon
    "x_d5L": {"learner": "xgb", "eta": 0.02, "rounds": 3000, "ckpts": [1500, 1800, 2100, 2500, 3000]},
    # Astra r4 (2026-11-13): meta rating_number/average_rating == full-train aggregates, so in g/s0 frames
    # meta - observed reveals held-out counts/ratings, while at test the difference is 0. Remove both (leak repair).
    "x_d5N": {"learner": "xgb", "eta": 0.02, "rounds": 2000, "ckpts": [1000, 1300, 1500, 1800, 2000],
              "zero": ["meta_log_nrating", "meta_avg_rating"]},
    "l_63": {"learner": "lgb", "num_leaves": 63, "rounds": 1500, "ckpts": LONG},
    "l_127": {"learner": "lgb", "num_leaves": 127, "rounds": 1500, "ckpts": LONG},
    # Learning-to-rank (2026-11-13). learner "xrank" = XGBoost with qid = (frame, user) groups; training keeps only
    # users with >= 1 positive among their candidates (no-positive groups have zero lambda gradient anyway). Raw
    # predictions are margins (not probabilities); eval_cfg maps them through RANK_XFORM before calibration.
    # Other params = XGB_BASE (depth 5, mcw 5, lambda 10, sub/col 0.8).
    "r_ndcg_top": {"learner": "xrank", "objective": "rank:ndcg", "lambdarank_pair_method": "topk",
                   "lambdarank_num_pair_per_sample": 20, "eta": 0.05, "rounds": 1500, "ckpts": RANK_CK},
    "r_ndcg_mean": {"learner": "xrank", "objective": "rank:ndcg", "lambdarank_pair_method": "mean",
                    "lambdarank_num_pair_per_sample": 8, "eta": 0.05, "rounds": 1500, "ckpts": RANK_CK},
    "r_pair": {"learner": "xrank", "objective": "rank:pairwise", "lambdarank_pair_method": "mean",
               "lambdarank_num_pair_per_sample": 8, "eta": 0.05, "rounds": 1500, "ckpts": RANK_CK},
}
NONPARAM: Final = ("learner", "rounds", "ckpts", "zero")


def zero_cols(X: np.ndarray, cfgs: list[dict]) -> None:
    """Constant-ify the config's "zero" feature columns in the TRAINING matrix (trees then never split on them, so
    apply-time values are irrelevant). All configs sharing one training matrix must agree."""
    names = {tuple(c.get("zero", ())) for c in cfgs}
    assert len(names) == 1, f"configs disagree on zeroed columns: {names}"
    for name in names.pop():
        X[:, S.FEATS.index(name)] = 0.0


def is_xgb(learner: str) -> bool:
    return learner in ("xgb", "xrank")


def ext_of(learner: str) -> str:
    return "ubj" if is_xgb(learner) else "txt"


# ---- ranking-score transforms (margins -> positive scores before calibration 0.15); chosen on seed 0
def _user_softmax(u: np.ndarray, m: np.ndarray) -> np.ndarray:
    mx = pd.Series(m).groupby(u).transform("max").to_numpy()
    e = np.exp(m - mx)
    return e / pd.Series(e).groupby(u).transform("sum").to_numpy()


def _ref_quantile(u: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Global rank of the margin mapped onto the sorted seed-0 x_d5L (it1500, cf) probabilities."""
    ref = np.sort(np.load(pred_path("x_d5L", 0, 1500, "cf")).astype(np.float64))
    return ref[np.argsort(np.argsort(m, kind="stable"), kind="stable")]


XFORMS: Final = {"sigmoid": lambda u, m: 1.0 / (1.0 + np.exp(-m)), "softmax": _user_softmax,
                 "refq": _ref_quantile}
# picked on seed 0 / va0 (2026-11-13): refq ~= no calibration > softmax >> sigmoid (sigmoid/softmax squash the margin
# spread so the 0.15 popularity factor dominates). refq needs s0 reference preds -> eval only, not test_preds.
RANK_XFORM: Final = "refq"
REFS: Final = {"R_A_J3": "no fix, depth5/500 bag3", "C2_count0.8_J3": "count fix 0.8, depth5/500 bag3"}


def pred_path(cfg: str, seed: int, it: int, fix: str) -> Path:
    return PRED / f"{cfg}_seed{seed}_it{it}_{fix}.npy"


def log(**kw) -> None:
    print(json.dumps(kw), flush=True)


def note_time(key: str, sec: float) -> None:
    path = OUT / "fit_times.json"
    d = json.loads(path.read_text()) if path.exists() else {}
    d[key] = round(sec)
    path.write_text(json.dumps(d, indent=1))


def fit_times() -> dict:
    path = OUT / "fit_times.json"
    return json.loads(path.read_text()) if path.exists() else {}


# ----------------------------------------------------------------------------- data / fitting

def stack(parts: list[tuple[str, np.ndarray | None]], extra: list[np.ndarray] | None = None):
    """Preallocated (X, y) of the given (frame key, row mask | None) parts (sim_deploy.fit_predict pattern).
    extra: optional list (one per part) of (rows, e) float32 arrays appended as columns."""
    n = [int(m.sum()) if m is not None else len(S.arr(k, "user")) for k, m in parts]
    ne = 0 if extra is None else extra[0].shape[1]
    X = np.empty((sum(n), len(S.FEATS) + ne), np.float32)
    y = np.empty(sum(n), np.float32)
    pos = 0
    for j, ((k, m), c) in enumerate(zip(parts, n)):
        Xk = S.Xof(k)
        X[pos : pos + c, : len(S.FEATS)] = Xk[m] if m is not None else Xk
        if ne:
            X[pos : pos + c, len(S.FEATS):] = extra[j]
        yk = S.arr(k, "label")
        y[pos : pos + c] = yk[m] if m is not None else yk
        pos += c
        gc.collect()
    return X, y


def rank_parts(keys: list[str]) -> tuple[list[tuple[str, np.ndarray]], np.ndarray]:
    """Row masks keeping users with >= 1 positive in each frame, plus qid = frame index * N_USERS + user for the
    stacked rows (frames are concatenated in order; each frame's rows are sorted by user, asserted)."""
    from src.data import N_USERS

    parts, qids = [], []
    for j, k in enumerate(keys):
        u, y = S.arr(k, "user"), S.arr(k, "label")
        assert (np.diff(u) >= 0).all(), f"{k} rows not grouped by user"
        m = np.isin(u, np.unique(u[y > 0]))
        parts.append((k, m))
        qids.append(j * N_USERS + u[m].astype(np.int64))
    return parts, np.concatenate(qids)


def make_train(learner: str, X: np.ndarray, y: np.ndarray, qid: np.ndarray | None = None):
    if is_xgb(learner):
        import xgboost as xgb

        return xgb.QuantileDMatrix(X, y, qid=qid, max_bin=255)
    import lightgbm as lgb

    d = lgb.Dataset(X, y, params={"max_bin": 255, "feature_pre_filter": False, "verbose": -1}, free_raw_data=True)
    d.construct()
    return d


def fit(c: dict, dtr, seed: int, rounds: int | None = None):
    over = {k: v for k, v in c.items() if k not in NONPARAM}
    n = rounds or c["rounds"]
    t0 = time.monotonic()

    def progress(i: int) -> None:
        if (i + 1) % 100 == 0:
            log(progress=i + 1, of=n, sec=round(time.monotonic() - t0))

    if is_xgb(c["learner"]):
        import xgboost as xgb

        class CB(xgb.callback.TrainingCallback):
            def after_iteration(self, model, epoch, evals_log):
                progress(epoch)
                return False

        return xgb.train({**XGB_BASE, **over, "seed": seed}, dtr, n, callbacks=[CB()])
    import lightgbm as lgb

    return lgb.train({**LGB_BASE, **over, "seed": seed}, dtr, n, callbacks=[lambda env: progress(env.iteration)])


def predict(model, X: np.ndarray, it: int) -> np.ndarray:
    if hasattr(model, "inplace_predict"):
        return model.inplace_predict(X, iteration_range=(0, it))
    return model.predict(X, num_iteration=it)


def load_model(learner: str, path: Path):
    if is_xgb(learner):
        import xgboost as xgb

        m = xgb.Booster()
        m.load_model(str(path))
        return m
    import lightgbm as lgb

    return lgb.Booster(model_file=str(path))


def apply_X(key: str, fix: str, rows: slice | np.ndarray | None = None) -> np.ndarray:
    X = S.Xof(key)
    X = np.ascontiguousarray(X if rows is None else X[rows])
    return S.count_rescale(0.8)(X) if fix == "cf" else X


CHUNK: Final = 1_500_000


def predict_frame(model, key: str, fix: str, its: list[int]) -> dict[int, np.ndarray]:
    """Predictions of `model` on every row of frame `key` at each iteration count, in row chunks (bounded memory)."""
    n = len(S.arr(key, "user"))
    out = {it: np.empty(n, np.float32) for it in its}
    for a in range(0, n, CHUNK):
        Xc = apply_X(key, fix, slice(a, min(a + CHUNK, n)))
        for it in its:
            out[it][a : a + len(Xc)] = predict(model, Xc, it)
        del Xc
    return out


def train(cfgs: list[str], seeds: list[int]) -> None:
    PRED.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    for learner in ("xgb", "xrank", "lgb"):
        todo = [(c, s) for c in cfgs for s in seeds if CONFIGS[c]["learner"] == learner and
                not all(pred_path(c, s, it, fx).exists() for it in CONFIGS[c]["ckpts"] for fx in FIXES)]
        if not todo:
            continue
        t0 = time.monotonic()
        if learner == "xrank":
            parts, qid = rank_parts(GTRAIN)
        else:
            parts, qid = [(k, None) for k in GTRAIN], None
        X, y = stack(parts)
        zero_cols(X, [CONFIGS[c] for c, _ in todo])
        n, npos = len(y), int(y.sum())
        dtr = make_train(learner, X, y, qid)
        del X, y, qid
        gc.collect()
        log(built=learner, train=GTRAIN, rows=n, pos=npos, sec=round(time.monotonic() - t0))
        for c, s in todo:
            t0 = time.monotonic()
            m = fit(CONFIGS[c], dtr, s)
            sec = time.monotonic() - t0
            note_time(f"{c}_seed{s}", sec)
            m.save_model(str(MODELS / f"{c}_seed{s}.{ext_of(learner)}"))
            for fx in FIXES:
                for it, p in predict_frame(m, "s0", fx, CONFIGS[c]["ckpts"]).items():
                    np.save(pred_path(c, s, it, fx), p)
                gc.collect()
            log(fit=c, seed=s, sec=round(sec))
            del m
            gc.collect()
        del dtr
        gc.collect()


# ----------------------------------------------------------------------------- evaluation

_EV: dict = {}


def ev() -> dict:
    if not _EV:
        _EV.update(S.outer_eval())
        _EV["u"], _EV["i"], _EV["y"] = S.s0_frame()
    return _EV


def hits_path(name: str) -> Path:
    for p in (OUT / f"{name}_hits.npy", S.SIM / f"{name}_hits.npy"):
        if p.exists():
            return p
    raise FileNotFoundError(name)


def raw_of(name: str) -> np.ndarray:
    for p in (OUT / f"{name}_raw.npy", S.SIM / f"{name}_raw.npy"):
        if p.exists():
            return np.load(p)
    raise FileNotFoundError(name)


def seed0_ref(fix: str) -> str:
    """Seed-0 member of the sim_v1 reference bags (same booster for both fixes; transform only at apply time)."""
    name = f"ref_seed0_{fix}"
    if not (OUT / f"{name}_hits.npy").exists():
        e = ev()
        src = {"nofix": "R_A_J3", "cf": "C2_count0.8_J3"}[fix]
        raw = np.load(S.SIM / "preds" / f"{src}_t0_seed0.npy")
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(OUT / f"{name}_raw.npy", raw)
        np.save(OUT / f"{name}_hits.npy", S.hits_world(e["u"], e["i"], e["y"], raw, e["expected"]))
    return name


def record(name: str, result: dict) -> None:
    path = OUT / "result.json"
    data = json.loads(path.read_text()) if path.exists() else {
        "protocol": "clean deployment A (sim_deploy.run_A): train all rows of runs/sim_v1/inner1..3, predict s0, "
                    "calibration 0.15 Recall@20 vs va0; 'cf' = count features x0.8 at apply time",
        "references": {k: float(np.load(S.SIM / f"{k}_hits.npy").sum() / S.outer_eval()["den"].sum()) for k in REFS},
        "configs": {}}
    data["configs"][name] = result
    path.write_text(json.dumps(data, indent=2))
    short = {k: v for k, v in result.items() if not isinstance(v, dict) and k not in ("params", "fit_sec")}
    short.update({k: [round(v["delta"], 6), [round(x, 6) for x in v["ci95"]], round(v["fold0_delta"], 6),
                      round(v["fold1_delta"], 6)] for k, v in result.items() if k.startswith("vs_")})
    log(result=name, **short)


def evaluate(name: str, raw: np.ndarray, meta: dict, u=None, i=None, y=None, gamma: float = 0.15) -> np.ndarray:
    e = ev()
    u = e["u"] if u is None else u
    hits = S.hits_world(u, e["i"] if i is None else i, e["y"] if y is None else y, raw, e["expected"], gamma)
    if gamma != 0.15:
        meta = {**meta, "gamma": gamma}
    np.save(OUT / f"{name}_hits.npy", hits)
    if len(raw) == len(e["u"]):
        np.save(OUT / f"{name}_raw.npy", raw)
    den = e["den"]
    fix = meta.get("fix", "nofix")
    refs = {"R_A_J3": S.SIM / "R_A_J3_hits.npy", "C2_count0.8_J3": S.SIM / "C2_count0.8_J3_hits.npy"}
    if meta.get("seeds") == 1:
        refs["ref_seed0_" + fix] = hits_path(seed0_ref(fix))
    for extra in meta.get("paired", []):
        refs[extra] = hits_path(extra)
    res = {**meta, "recall": float(hits.sum() / den.sum()), "hits": int(hits.sum())}
    for k, p in refs.items():
        c = B.compare(hits, np.load(p), den)
        res["vs_" + k] = {kk: c[kk] for kk in ("delta", "extra_hits", "ci95", "fold0_delta", "fold1_delta")}
    record(name, res)
    return hits


def eval_cfg(cfg: str, seeds: list[int], its: list[int] | None, paired: list[str] = ()) -> None:
    times = fit_times()
    for fx in FIXES:
        for it in its or CONFIGS[cfg]["ckpts"]:
            paths = [pred_path(cfg, s, it, fx) for s in seeds]
            if not all(p.exists() for p in paths):
                log(skip=cfg, it=it, fix=fx, reason="missing preds")
                continue
            raw = np.mean([np.load(p).astype(np.float64) for p in paths], 0)
            meta = {"cfg": cfg, "params": {k: v for k, v in CONFIGS[cfg].items() if k != "ckpts"}, "iterations": it,
                    "fix": fx, "seeds": len(seeds), "seed_list": seeds,
                    "fit_sec": [times.get(f"{cfg}_seed{s}") for s in seeds]}
            if CONFIGS[cfg]["learner"] == "xrank":  # bag = mean margin, then transform
                raw = XFORMS[RANK_XFORM](ev()["u"], raw)
                meta |= {"xform": RANK_XFORM, "paired": [p.format(fix=fx) for p in paired]}
            evaluate(f"{cfg}_b{len(seeds)}_it{it}_{fx}", raw, meta)


def xforms(cfg: str, seed: int, its: list[int], fix: str, paired: list[str]) -> None:
    """Seed-level choice of the margin -> score transform: every XFORMS entry with calibration 0.15, plus the raw
    margin without calibration (gamma 0; within-user order only)."""
    u = ev()["u"]
    for it in its:
        m = np.load(pred_path(cfg, seed, it, fix)).astype(np.float64)
        base = {"cfg": cfg, "iterations": it, "fix": fix, "seed_list": [seed], "paired": paired}
        for xf, f in XFORMS.items():
            evaluate(f"{cfg}_s{seed}_it{it}_{fix}_x{xf}", f(u, m), {**base, "xform": xf})
        evaluate(f"{cfg}_s{seed}_it{it}_{fix}_nocal", m, {**base, "xform": "none"}, gamma=0.0)


def blend(name: str, members: list[str], weights: list[float], fix: str, paired: list[str]) -> None:
    """Within-user rank blend (as attn2_rerank.blend), mapped back to the first member's score distribution."""
    u = ev()["u"]
    raws = [raw_of(m) for m in members]
    ranks = [pd.Series(r).groupby(u).rank(pct=True).to_numpy() for r in raws]
    raw = sum(w * r for w, r in zip(weights, ranks)) / sum(weights)
    raw = np.sort(raws[0])[np.argsort(np.argsort(raw, kind="stable"), kind="stable")]
    evaluate(name, raw, {"setup": "rank_blend", "members": members, "weights": weights, "fix": fix,
                         "paired": paired})


# ----------------------------------------------------------------------------- two-stage cascade

def within_user_rank(u: np.ndarray, s: np.ndarray) -> np.ndarray:
    return pd.Series(s).groupby(u).rank(ascending=False, method="first").to_numpy(np.float32)


def stage1_xfit(cfg1: str, it1: int, seed: int) -> dict[str, np.ndarray]:
    """Stage-1 scores on every G_j row, out-of-fold by user (2 folds u % 2 over G_1..G_3). Only G-world labels
    (va0j) are used; va0 is never touched."""
    paths = {k: PRED / f"cas1_{cfg1}_it{it1}_seed{seed}_{k}.npy" for k in GTRAIN}
    if all(p.exists() for p in paths.values()):
        return {k: np.load(p) for k, p in paths.items()}
    out = {k: np.full(len(S.arr(k, "user")), np.nan, np.float32) for k in GTRAIN}
    for f in (0, 1):
        t0 = time.monotonic()
        X, y = stack([(k, S.arr(k, "user") % 2 != f) for k in GTRAIN])
        dtr = make_train(CONFIGS[cfg1]["learner"], X, y)
        del X, y
        gc.collect()
        m = fit(CONFIGS[cfg1], dtr, seed, it1)
        del dtr
        gc.collect()
        for k in GTRAIN:
            te = S.arr(k, "user") % 2 == f
            out[k][te] = predict(m, np.ascontiguousarray(S.Xof(k)[te]), it1)
        log(cascade_xfit=cfg1, fold=f, sec=round(time.monotonic() - t0))
        del m
        gc.collect()
    for k in GTRAIN:
        assert not np.isnan(out[k]).any()
        np.save(paths[k], out[k])
    return out


def cascade(cfg1: str, it1: int, k: int, cfg2: str, it2s: list[int], seed: int = 0) -> None:
    """Stage 1 = CONFIGS[cfg1] at it1 (the full-G model already trained by `train`, seed `seed`). Stage 2 =
    CONFIGS[cfg2] on the stage-1 top-k rows (cross-fitted stage-1 scores) of G_1..G_3 with base features + stage-1
    score + within-user stage-1 rank. On s0: final = stage-2 prob for stage-1 top-k rows, stage-1 prob below."""
    import xgboost as xgb

    tag = f"cas_{cfg1}_it{it1}_k{k}_{cfg2}"
    if not all(pred_path(tag, seed, it, fx).exists() for it in it2s for fx in FIXES):
        sc = stage1_xfit(cfg1, it1, seed)
        parts, extra, kept, tot = [], [], 0, 0
        for g in GTRAIN:
            u = S.arr(g, "user")
            rk = within_user_rank(u, sc[g])
            keep = rk <= k
            lab = S.arr(g, "label")
            kept, tot = kept + int(lab[keep].sum()), tot + int(lab.sum())
            parts.append((g, keep))
            extra.append(np.stack([sc[g][keep], rk[keep]], 1))
        X, y = stack(parts, extra)
        log(cascade_stage2_rows=len(y), pos=int(y.sum()), share_of_G_positives_in_topk=kept / tot)
        dtr = xgb.QuantileDMatrix(X, y, max_bin=255)
        del X, y, extra
        gc.collect()
        t0 = time.monotonic()
        m2 = fit(CONFIGS[cfg2], dtr, seed, max(it2s))
        note_time(f"{tag}_seed{seed}", time.monotonic() - t0)
        del dtr
        learner1 = CONFIGS[cfg1]["learner"]
        m1 = load_model(learner1, MODELS / f"{cfg1}_seed{seed}.{'ubj' if learner1 == 'xgb' else 'txt'}")
        u0 = ev()["u"]
        for fx in FIXES:
            s1 = predict_frame(m1, "s0", fx, [it1])[it1]
            rk = within_user_rank(u0, s1)
            top = rk <= k
            Z = np.concatenate([apply_X("s0", fx, top), s1[top, None], rk[top, None]], 1)
            for it in it2s:
                p = s1.copy()
                p[top] = predict(m2, Z, it)
                np.save(pred_path(tag, seed, it, fx), p)
            del Z
            gc.collect()
        log(cascade_fit=tag, sec=round(time.monotonic() - t0))
    for fx in FIXES:
        for it in it2s:
            evaluate(f"{tag}_b1_it{it}_{fx}", np.load(pred_path(tag, seed, it, fx)).astype(np.float64),
                     {"setup": "cascade", "stage1_cfg": cfg1, "stage1_it": it1, "k": k, "stage2_cfg": cfg2,
                      "stage2_it": it, "fix": fx, "seeds": 1, "paired": [f"{cfg1}_b1_it{it1}_{fx}"]})


# ----------------------------------------------------------------------------- test predictions

def test_preds(cfg: str, it: int, frames: list[str], seeds: list[int], tag: str) -> None:
    """Real-submission twin: fit on ALL rows of `frames` (s0..s2 or s0..s3), predict the test frame with and without
    the count fix. Saves runs/rr_v2/test_raw_<tag>.npy (no fix) and test_raw_count0.8_<tag>.npy, aligned with
    runs/attn2_v1/frames/test/{user,item}.npy. No submission CSV is written."""
    learner = CONFIGS[cfg]["learner"]
    ext = ext_of(learner)
    MODELS.mkdir(parents=True, exist_ok=True)
    paths = [MODELS / f"test_{cfg}_it{it}_{''.join(f[1:] for f in frames)}_seed{s}.{ext}" for s in seeds]
    dtr = None
    for s, path in zip(seeds, paths):
        if path.exists():
            continue
        if dtr is None:
            t0 = time.monotonic()
            parts, qid = rank_parts(frames) if learner == "xrank" else ([(f, None) for f in frames], None)
            X, y = stack(parts)
            zero_cols(X, [CONFIGS[cfg]])
            n = len(y)
            dtr = make_train(learner, X, y, qid)
            del X, y
            gc.collect()
            log(built_test=learner, frames=frames, rows=n, sec=round(time.monotonic() - t0))
        t0 = time.monotonic()
        m = fit(CONFIGS[cfg], dtr, s, it)
        m.save_model(str(path))
        log(test_model=str(path), sec=round(time.monotonic() - t0))
        del m
        gc.collect()
    del dtr
    gc.collect()
    models = [load_model(learner, p) for p in paths]
    for fx, name in (("nofix", f"test_raw_{tag}.npy"), ("cf", f"test_raw_count0.8_{tag}.npy")):
        rr = np.mean([predict_frame(m, "test", fx, [it])[it].astype(np.float64) for m in models], 0)
        if learner == "xrank":  # margins -> positive scores (refq would need a test-frame reference; not used)
            assert RANK_XFORM != "refq"
            rr = XFORMS[RANK_XFORM](S.arr("test", "user"), rr)
        np.save(OUT / name, rr)
        log(wrote=str(OUT / name), rows=len(rr), mean=float(rr.mean()))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "eval", "blend", "cascade", "test", "xforms"])
    p.add_argument("--cfgs", nargs="*", default=[])
    p.add_argument("--seeds", type=int, nargs="*", default=[0])
    p.add_argument("--its", type=int, nargs="*", default=None)
    p.add_argument("--frames", nargs="*", default=["s0", "s1", "s2"])
    p.add_argument("--name")
    p.add_argument("--members", nargs="*", default=[])
    p.add_argument("--weights", nargs="*", type=float, default=[])
    p.add_argument("--fix", default="cf")
    p.add_argument("--paired", nargs="*", default=[])
    p.add_argument("--cfg1")
    p.add_argument("--it1", type=int)
    p.add_argument("--k", type=int, default=60)
    p.add_argument("--cfg2", default="x_ref")
    p.add_argument("--tag")
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "train":
        train(a.cfgs, a.seeds)
    elif a.cmd == "eval":
        for c in a.cfgs:
            eval_cfg(c, a.seeds, a.its, a.paired)
    elif a.cmd == "xforms":
        for c in a.cfgs:
            xforms(c, a.seeds[0], a.its or CONFIGS[c]["ckpts"], a.fix, a.paired)
    elif a.cmd == "blend":
        blend(a.name, a.members, a.weights or [1.0] * len(a.members), a.fix, a.paired)
    elif a.cmd == "cascade":
        cascade(a.cfg1, a.it1, a.k, a.cfg2, a.its or [300, 500], a.seeds[0])
    elif a.cmd == "test":
        for c, it in zip(a.cfgs, a.its):
            test_preds(c, it, a.frames, a.seeds, a.tag if len(a.cfgs) == 1 else f"{a.tag}_{c}")


if __name__ == "__main__":
    main()

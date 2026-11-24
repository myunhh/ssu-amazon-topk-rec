"""Boost experiments on submission 24's fixed candidate frame (split seed 0, random 20% holdout).

Evaluation is identical to src/latent_cv.py: LightGBM binary bag (mean probability), folds by user id,
item calibration gamma 0.15, micro Recall@20, paired-user normal CI vs the cached baseline hits.
New feature columns are cached as runs/boost_v1/feats/<name>.npy aligned with the frame's row order.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Final

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import rerank as R
from src.data import N_ITEMS, N_USERS, Histories, load_train, split
from src.ensemble import zscore_unseen

OUT: Final = Path("runs/boost_v1")
FEAT_DIR: Final = OUT / "feats"
PRED_DIR: Final = OUT / "preds"
FRAME: Final = Path("runs/latent_cross_v1/features.pkl")
BASE_PRED: Final = Path("runs/latent_cross_v1")
BASE_FEATURES: Final = R.FEATS_V3 + R.CG_FEATS["ev"]
BASELINE_CV: Final = 0.06993177190235512

CTX_SCORES: Final = ["z_blend", "z_attn", "z_cg", "z_ease", "cg_top3", "z_episode"]
GROUPS: Final = {
    "ctx": [f"{s}_{k}" for s in CTX_SCORES for k in ("gap20", "gapmax", "pct")] + ["n_cand", "crowd_leaf", "crowd_store"],
    "co": ["co_max", "co_sum", "co_n2", "jac_max", "lift_max", "nb2", "nb3", "nb2_frac"],
    "ease": ["z_ease50", "z_ease5000", "z_easer4"],
    "emb": ["emb_max", "emb_mean", "emb_top3"],
}


# ----------------------------------------------------------------------------- data

def load_frame(extra: list[str] = ()) -> pd.DataFrame:
    df = pd.read_pickle(FRAME)
    df = df[["user", "item", "label", *BASE_FEATURES]].copy()
    for c in BASE_FEATURES:
        if df[c].dtype != np.float32:
            df[c] = df[c].astype(np.float32)
    for c in extra:
        df[c] = load_feat(c)
    gc.collect()
    return df


def split0() -> tuple[pd.DataFrame, pd.DataFrame]:
    return split(load_train(), "random", 0.2, 0)


def save_feat(name: str, values: np.ndarray, n: int) -> None:
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (n,):
        raise ValueError(f"{name}: shape {values.shape} != ({n},)")
    np.save(FEAT_DIR / f"{name}.npy", values)


def load_feat(name: str) -> np.ndarray:
    return np.load(FEAT_DIR / f"{name}.npy")


def bounds_of(u: np.ndarray) -> np.ndarray:
    assert (np.diff(u) >= 0).all()
    return np.searchsorted(u, np.arange(N_USERS + 1))


# ----------------------------------------------------------------------------- evaluation

def gt_denominators() -> tuple[np.ndarray, np.ndarray]:
    tr, va = split0()
    gt = Histories.from_df(va).items
    expected = 0.25 * np.bincount(tr.item_id, minlength=N_ITEMS)
    return expected, np.array([min(len(g), 20) for g in gt])


def hits_of(df: pd.DataFrame, raw: np.ndarray, expected: np.ndarray, gamma: float = 0.15) -> np.ndarray:
    rr = R.calibrate(raw, df["item"].to_numpy(), expected, gamma) if gamma > 0 else raw
    t = pd.DataFrame({"user": df["user"].to_numpy(), "rr": rr, "label": df["label"].to_numpy()})
    top = t.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    return top.groupby("user")["label"].sum().reindex(range(N_USERS), fill_value=0).to_numpy()


def compare(hits: np.ndarray, base: np.ndarray, den: np.ndarray) -> dict:
    score, b = hits.sum() / den.sum(), base.sum() / den.sum()
    delta = score - b
    resid = hits - base - delta * den
    se = float(resid.std(ddof=1) / np.sqrt(N_USERS) / den.mean())
    users = np.arange(N_USERS)
    fold = {f"fold{k}_delta": float((hits - base)[users % 2 == k].sum() / den[users % 2 == k].sum()) for k in (0, 1)}
    return {"cv": float(score), "hits": int(hits.sum()), "delta": float(delta), "extra_hits": int((hits - base).sum()),
            "ci95": [delta - 1.96 * se, delta + 1.96 * se], **fold}


def baseline_raw(df: pd.DataFrame, seeds=range(5)) -> np.ndarray:
    folds = df["user"].to_numpy() % 2
    raw = np.empty(len(df))
    for k in (0, 1):
        raw[folds == k] = np.mean([np.load(BASE_PRED / f"baseline_fold{k}_seed{s}.npy") for s in seeds], 0)
    return raw


def params_for(seed: int, over: dict | None = None) -> dict:
    p = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 1000,
         "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "verbose": -1, "seed": seed}
    p.update(over or {})
    return p


def fit_xgb(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, seed: int, over: dict) -> np.ndarray:
    import xgboost as xgb

    p = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 5, "eta": 0.05,
         "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5.0, "lambda": 10.0,
         "max_bin": 255, "nthread": 8, "seed": seed}
    p.update({k: v for k, v in over.items() if k not in ("learner", "rounds")})
    m = xgb.train(p, xgb.DMatrix(Xtr, ytr), int(over.get("rounds", 500)))
    return m.predict(xgb.DMatrix(Xte))


def fit_oof(df: pd.DataFrame, name: str, feats: list[str], folds: np.ndarray, seeds=range(5),
            train_mask: np.ndarray | None = None, over: dict | None = None, rounds: int = 600) -> np.ndarray:
    """Mean-probability bag over seeds; cached per (name, fold, seed). `train_mask` restricts training rows."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    spec = {"feats": feats, "over": over or {}, "rounds": rounds, "n_folds": int(folds.max()) + 1,
            "train_rows": None if train_mask is None else int(train_mask.sum())}
    spec_path = PRED_DIR / f"{name}.json"
    if spec_path.exists() and json.loads(spec_path.read_text()) != spec:
        raise SystemExit(f"cached predictions for {name} were made with a different spec")
    spec_path.write_text(json.dumps(spec))
    raw = np.zeros(len(df))
    y = df["label"].to_numpy()
    for k in range(int(folds.max()) + 1):
        te = folds == k
        tr = ~te if train_mask is None else (~te & train_mask)
        preds = []
        for s in seeds:
            path = PRED_DIR / f"{name}_fold{k}_seed{s}.npy"
            if not path.exists():
                t0 = time.monotonic()
                if (over or {}).get("learner") == "xgb":
                    np.save(path, fit_xgb(df.loc[tr, feats].to_numpy(np.float32), y[tr],
                                          df.loc[te, feats].to_numpy(np.float32), s, over))
                    print(json.dumps({"fit": name, "fold": k, "seed": s, "sec": round(time.monotonic() - t0)}), flush=True)
                    preds.append(np.load(path))
                    continue
                m = lgb.train(params_for(s, over), lgb.Dataset(df.loc[tr, feats].to_numpy(np.float32), y[tr],
                                                               feature_name=feats, free_raw_data=True), rounds)
                np.save(path, m.predict(df.loc[te, feats].to_numpy(np.float32)))
                if s == 0 and k == 0:
                    imp = dict(zip(feats, m.feature_importance("gain").round().astype(int).tolist()))
                    (PRED_DIR / f"{name}_importance.json").write_text(json.dumps(imp))
                print(json.dumps({"fit": name, "fold": k, "seed": s, "rows": int(tr.sum()),
                                  "sec": round(time.monotonic() - t0, 1)}), flush=True)
            preds.append(np.load(path))
        raw[te] = np.mean(preds, 0)
    return raw


def record(name: str, result: dict) -> None:
    path = OUT / "result.json"
    data = json.loads(path.read_text()) if path.exists() else {"baseline_cv": BASELINE_CV, "configs": {}}
    data["configs"][name] = result
    path.write_text(json.dumps(data, indent=2))
    print(json.dumps({"result": name, **result}), flush=True)


# ----------------------------------------------------------------------------- feature groups

def feat_ctx(df: pd.DataFrame) -> None:
    """Within-user list context: gap to the user's 20th-best and best value, within-user percentile, pool size, crowding."""
    u = df["user"].to_numpy()
    g = df.groupby("user", sort=False)
    n = len(df)
    for s in CTX_SCORES:
        v = df[s].to_numpy(np.float32)
        mx = g[s].transform("max").to_numpy(np.float32)
        top20 = g[s].transform(lambda x: np.partition(x.to_numpy(), -20)[-20] if len(x) >= 20 else x.min())
        save_feat(f"{s}_gap20", v - top20.to_numpy(np.float32), n)
        save_feat(f"{s}_gapmax", v - mx, n)
        save_feat(f"{s}_pct", g[s].rank(pct=True).to_numpy(np.float32), n)
    save_feat("n_cand", g["item"].transform("size").to_numpy(np.float32), n)
    stats = R.item_stats(split0()[0])
    it = df["item"].to_numpy()
    top = (df["blend_rank"].to_numpy() < 20)
    for key in ("leaf", "store"):
        code = stats[key][it].astype(np.int64)
        valid = code >= 0
        key_u = u.astype(np.int64) * (int(stats[key].max()) + 2) + np.where(valid, code, -1) + 1
        cnt = pd.Series(top.astype(np.int32)).groupby(key_u).transform("sum").to_numpy()
        crowd = np.where(valid, cnt - top, 0)
        save_feat(f"crowd_{key}", crowd, n)


def feat_co(df: pd.DataFrame) -> None:
    """Raw co-occurrence evidence between candidate and history, and user-neighbour support (train part only)."""
    tr, _ = split0()
    hist = Histories.from_df(tr)
    X = (hist.csr() > 0).astype(np.float32).tocsr()
    C = (X.T @ X).tocsr()
    assert C.max() < 65535
    Cd = C.astype(np.uint16).toarray()
    del C
    np.fill_diagonal(Cd, 0)
    cnt = np.asarray(X.sum(0)).ravel().astype(np.float32)
    u, it = df["user"].to_numpy(), df["item"].to_numpy()
    b = bounds_of(u)
    out = {k: np.zeros(len(df), np.float32) for k in ("co_max", "co_sum", "co_n2", "jac_max", "lift_max")}
    for user in range(N_USERS):
        sl = slice(b[user], b[user + 1])
        if sl.start == sl.stop:
            continue
        h, c = hist.items[user], it[sl]
        M = Cd[np.ix_(h, c)].astype(np.float32)
        out["co_max"][sl] = M.max(0)
        out["co_sum"][sl] = M.sum(0)
        out["co_n2"][sl] = (M >= 2).sum(0)
        out["jac_max"][sl] = (M / (cnt[h][:, None] + cnt[c][None, :] - M)).max(0)
        out["lift_max"][sl] = np.log1p((M * N_USERS / (cnt[h][:, None] * cnt[c][None, :])).max(0))
    del Cd
    for k, v in out.items():
        save_feat(k, v, len(df))
    nb = {k: np.zeros(len(df), np.float32) for k in ("nb2", "nb3", "nb2_frac")}
    XT = X.T.tocsr()
    for lo in range(0, N_USERS, 2048):
        users = np.arange(lo, min(lo + 2048, N_USERS))
        # overlap counts with every user; the user itself is included but only adds to its own (seen,
        # never-candidate) items, so it is removed from the neighbour count only.
        O = (X[users] @ XT).tocsr()
        N2 = (O >= 2).astype(np.float32)
        N3 = (O >= 3).astype(np.float32)
        del O
        A2, A3 = (N2 @ X).toarray(), (N3 @ X).toarray()
        n2 = np.asarray(N2.sum(1)).ravel() - 1
        sel = np.flatnonzero((u >= lo) & (u < lo + 2048))
        r, c = u[sel] - lo, it[sel]
        nb["nb2"][sel], nb["nb3"][sel] = A2[r, c], A3[r, c]
        nb["nb2_frac"][sel] = A2[r, c] / np.maximum(n2[r], 1)
        print(json.dumps({"nb_block": int(lo)}), flush=True)
    for k, v in nb.items():
        save_feat(k, v, len(df))


def feat_ease(df: pd.DataFrame) -> None:
    """Multi-scale EASE z-scores (lambda 50 / 5000) and EASE(500) fit on rating>=4 interactions, scored on full history."""
    from src.models.ease import EASE

    tr, _ = split0()
    hist = Histories.from_df(tr)
    X = hist.csr()
    u, it = df["user"].to_numpy(), df["item"].to_numpy()
    good = Histories.from_df(tr[tr.rating >= 4])
    for name, lam, fitX in (("z_ease50", 50.0, X), ("z_ease5000", 5000.0, X), ("z_easer4", 500.0, good.csr())):
        m = EASE(lam).fit(fitX)
        m.X = X.astype(np.float32).tocsr()
        out = np.full(len(df), np.nan, np.float32)
        for lo in range(0, N_USERS, 2048):
            users = np.arange(lo, min(lo + 2048, N_USERS))
            sel = np.flatnonzero((u >= lo) & (u < lo + 2048))
            z = zscore_unseen(m.score(users), X[users])
            out[sel] = z[u[sel] - lo, it[sel]]
        save_feat(name, out, len(df))
        del m
        gc.collect()
        print(json.dumps({"ease_done": name}), flush=True)


def feat_emb(df: pd.DataFrame) -> None:
    """Cosine between candidate and history items in the trained attention item tables, averaged over the 10 val seeds."""
    import torch

    from src.train import load_checkpoint

    tables = []
    for ck in R.VAL_ATTN:
        model, _ = load_checkpoint(Path(ck), "cpu")
        with torch.no_grad():
            t = model.item_table().float().numpy()
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-8
        tables.append(t)
    E = np.concatenate(tables, 1) / np.sqrt(len(tables))  # dot product = mean cosine across seeds
    tr, _ = split0()
    hist = Histories.from_df(tr)
    u, it = df["user"].to_numpy(), df["item"].to_numpy()
    b = bounds_of(u)
    out = {k: np.zeros(len(df), np.float32) for k in GROUPS["emb"]}
    for user in range(N_USERS):
        sl = slice(b[user], b[user + 1])
        if sl.start == sl.stop:
            continue
        S = E[it[sl]] @ E[hist.items[user]].T
        out["emb_max"][sl] = S.max(1)
        out["emb_mean"][sl] = S.mean(1)
        out["emb_top3"][sl] = -np.sort(-S, axis=1)[:, :3].mean(1)
    for k, v in out.items():
        save_feat(k, v, len(df))


FEATURE_BUILDERS: Final = {"ctx": feat_ctx, "co": feat_co, "ease": feat_ease, "emb": feat_emb}


# ----------------------------------------------------------------------------- experiments

def run_features(group: str) -> None:
    need = ["user", "item", "blend_rank", *CTX_SCORES] if group == "ctx" else ["user", "item"]
    df = pd.read_pickle(FRAME)[need]
    gc.collect()
    t0 = time.monotonic()
    FEATURE_BUILDERS[group](df)
    for c in GROUPS[group]:
        v = load_feat(c)
        print(json.dumps({"feat": c, "nan": float(np.isnan(v).mean()), "mean": float(np.nanmean(v)),
                          "std": float(np.nanstd(v))}), flush=True)
    print(json.dumps({"features_done": group, "sec": round(time.monotonic() - t0)}), flush=True)


def run_cv(name: str, extra: list[str], over: dict | None = None, seeds=range(5)) -> None:
    df = load_frame(extra)
    expected, den = gt_denominators()
    base = np.load(BASE_PRED / "baseline_hits.npy")
    raw = fit_oof(df, name, BASE_FEATURES + extra, df["user"].to_numpy() % 2, seeds, over=over)
    np.save(OUT / f"{name}_raw.npy", raw)
    hits = hits_of(df, raw, expected)
    np.save(OUT / f"{name}_hits.npy", hits)
    record(name, {"features": extra, "params_override": over or {}, "bag": len(list(seeds)),
                  **compare(hits, base, den)})


def run_baseline_check() -> None:
    df = load_frame()
    expected, den = gt_denominators()
    base = np.load(BASE_PRED / "baseline_hits.npy")
    hits = hits_of(df, baseline_raw(df), expected)
    assert np.array_equal(hits, base), "baseline hits do not reproduce"
    record("baseline_repro", {"note": "cached latent_cross_v1 baseline predictions", **compare(hits, base, den)})


def run_curve() -> None:
    """Learning curve: 2-fold, train on 25/50/100% of the train-fold users (bag 5); 5-fold (80%) vs 2-fold, bag 3."""
    df = load_frame()
    expected, den = gt_denominators()
    base5 = np.load(BASE_PRED / "baseline_hits.npy")
    users = df["user"].to_numpy()
    rank = np.random.default_rng(123).permutation(N_USERS)  # nested user subsets
    folds2 = users % 2
    for frac in (0.25, 0.5):
        mask = rank[users] < frac * N_USERS
        raw = fit_oof(df, f"curve_f{int(frac * 100)}", BASE_FEATURES, folds2, train_mask=mask)
        record(f"curve_2fold_train{int(frac * 100)}pct", {"train_share_of_all_users": frac / 2,
               **compare(hits_of(df, raw, expected), base5, den)})
    base3 = hits_of(df, baseline_raw(df, range(3)), expected)
    record("curve_2fold_bag3_ref", {"train_share_of_all_users": 0.5, **compare(base3, base5, den)})
    raw = fit_oof(df, "curve_5fold", BASE_FEATURES, users % 5, range(3))
    record("curve_5fold_bag3", {"train_share_of_all_users": 0.8, "note": "compare vs curve_2fold_bag3_ref",
                                **compare(hits_of(df, raw, expected), base3, den)})


def run_blend(name: str, members: list[str], weights: list[float], mode: str) -> None:
    """Combine cached OOF raw predictions ('baseline' = cached submission-24 bag), then calibrate as usual."""
    df = load_frame()
    expected, den = gt_denominators()
    base = np.load(BASE_PRED / "baseline_hits.npy")
    raws = [baseline_raw(df) if m == "baseline" else np.load(OUT / f"{m}_raw.npy") for m in members]
    if mode == "prob":
        raw = sum(w * r for w, r in zip(weights, raws)) / sum(weights)
    else:  # within-user percentile ranks, mapped back to a probability scale via the first member's quantiles
        u = df["user"].to_numpy()
        ranks = [pd.Series(r).groupby(u).rank(pct=True).to_numpy() for r in raws]
        raw = sum(w * r for w, r in zip(weights, ranks)) / sum(weights)
        raw = np.sort(raws[0])[np.argsort(np.argsort(raw, kind="stable"), kind="stable")]
    np.save(OUT / f"{name}_raw.npy", raw)
    hits = hits_of(df, raw, expected)
    np.save(OUT / f"{name}_hits.npy", hits)
    record(name, {"blend": members, "weights": weights, "mode": mode, **compare(hits, base, den)})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["check", "curve", "features", "cv", "blend"])
    p.add_argument("--members", nargs="*", default=[])
    p.add_argument("--weights", nargs="*", type=float, default=[])
    p.add_argument("--mode", choices=["prob", "rank"], default="prob")
    p.add_argument("--group", choices=list(GROUPS))
    p.add_argument("--name")
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--groups", nargs="*", default=[])
    p.add_argument("--over", default="{}")
    p.add_argument("--bag", type=int, default=5)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "check":
        run_baseline_check()
    elif a.cmd == "curve":
        run_curve()
    elif a.cmd == "features":
        run_features(a.group)
    elif a.cmd == "blend":
        run_blend(a.name, a.members, a.weights or [1.0] * len(a.members), a.mode)
    else:
        extra = list(a.extra) + [c for g in a.groups for c in GROUPS[g]]
        run_cv(a.name, extra, json.loads(a.over) or None, range(a.bag))


if __name__ == "__main__":
    main()

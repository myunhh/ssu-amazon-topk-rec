"""Deployment simulation: does the reranker lose accuracy when trained in the "80% world" and applied in the
"100% world"?

Split 0's train part tr0 plays the role of the full train, its holdout va0 the role of the hidden test.
Inner splits tr0j, va0j = split(tr0, "random", 0.2, 100 + j) play the role of the outer holdout splits:
every interaction-derived component is rebuilt from tr0j only (exactly like src/boost_split.py does for an
outer split) and a candidate frame G_j with labels from va0j is built for all users.

Deployment A (today's recipe): XGBoost (submission-26 config) trained on all rows of G_1..G_J, applied to the
existing split-0 frame (features from tr0 components), scored against va0.  Nothing fitted here sees va0.

Outputs under runs/sim_v1/.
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
import torch

from src import boost_cv as B
from src import rerank as R
from src.data import N_ITEMS, N_USERS, Histories, load_train, split
from src.train import build_model, pick_device, train_step

SIM: Final = Path("runs/sim_v1")
FEATS: Final = list(B.BASE_FEATURES)
XGB_PARAMS: Final = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 5, "eta": 0.05,
                     "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5.0, "lambda": 10.0,
                     "max_bin": 255, "nthread": 8}
SINGLE_XGB_REF: Final = 0.069680  # runs/boost_v1/xgb_hits.npy (split 0 only, XGBoost bag)
AUG_XGB_REF: Final = 0.07118924575906801  # runs/boost_v1/aug_1_2_xgb_hits.npy (splits 0,1,2)


def jdir(j: int) -> Path:
    return SIM / f"inner{j}"


def inner_split(j: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr0, _ = B.split0()
    return split(tr0, "random", 0.2, 100 + j)


def attn_paths(j: int) -> list[str]:
    return [str(jdir(j) / f"attn_s{s}" / "model.pt") for s in range(len(R.VAL_ATTN))]


# ----------------------------------------------------------------------------- inner-world components

def train_attn(j: int) -> None:
    """Copy of boost_split.train_attn with the history taken from tr0j."""
    tr, _ = inner_split(j)
    hist = Histories.from_df(tr)
    device = pick_device()
    for s, ref in enumerate(R.VAL_ATTN):
        out = Path(attn_paths(j)[s])
        if out.exists():
            continue
        summary = json.loads((Path(ref).parent / "summary.json").read_text())
        cfg = {**summary["cfg"], "split_seed": f"inner{j}", "epochs": int(summary["best_epoch"]), "out": str(out.parent)}
        torch.manual_seed(cfg["seed"])
        rng = np.random.default_rng(cfg["seed"])
        model = build_model(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
        t0 = time.monotonic()
        for ep in range(1, cfg["epochs"] + 1):
            model.train()
            order = np.concatenate([rng.permutation(N_USERS) for _ in range(cfg["views"])])
            losses = [train_step(model, opt, hist, order[i : i + cfg["batch"]], rng, cfg, device)
                      for i in range(0, len(order), cfg["batch"])]
            print(json.dumps({"inner": j, "seed": s, "epoch": ep, "loss": float(np.mean(losses))}), flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": cfg, "state": model.state_dict(), "epoch": cfg["epochs"]}, out)
        print(json.dumps({"saved": str(out), "sec": round(time.monotonic() - t0)}), flush=True)
        del model, opt
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


def review_agg(j: int, tr: pd.DataFrame) -> Path:
    """Item vector = mean MiniLM embedding of the item's reviews in tr0j (copy of boost_split.review_agg)."""
    path = jdir(j) / "item_review.npy"
    if path.exists():
        return path
    z = np.load(R.ARTIFACTS / "review_minilm.npz")
    keep = pd.MultiIndex.from_arrays([z["user"], z["item"]]).isin(pd.MultiIndex.from_arrays([tr.user_id, tr.item_id]))
    assert keep.sum() == len(tr)
    it = z["item"][keep]
    S = np.zeros((N_ITEMS, z["emb"].shape[1]))
    np.add.at(S, it, z["emb"][keep].astype(np.float64))
    np.save(path, S / np.maximum(np.bincount(it, minlength=N_ITEMS), 1)[:, None])
    return path


def build_frame(j: int) -> None:
    """Candidate frame G_j (copy of boost_split.build_frame on tr0j / va0j), cached as float32 .npy."""
    d = jdir(j)
    if (d / "X.npy").exists():
        return
    tr, va = inner_split(j)
    hist = Histories.from_df(tr)
    rev = str(review_agg(j, tr).resolve())
    t0 = time.monotonic()
    comp = R.Components(hist, attn_paths(j), rev, pick_device())
    df = R.candidate_frame(comp, R.item_stats(tr), np.arange(N_USERS), 200, 30)
    del comp
    gc.collect()
    print(json.dumps({"stage": "candidates", "inner": j, "rows": len(df), "sec": round(time.monotonic() - t0)}), flush=True)
    gset = pd.DataFrame({"user": va.user_id, "item": va.item_id, "label": 1})
    df = df.merge(gset, on=["user", "item"], how="left").fillna({"label": 0})
    df["label"] = df["label"].astype(np.int32)
    R.add_time_feats(df, tr)
    R.add_episode_feats(df, hist)
    R.add_cg_feats(df, hist, rev, "ev")
    gt = Histories.from_df(va).items
    den = sum(min(len(g), 20) for g in gt)
    stats = {"inner": j, "rows": len(df), "positives": int(df.label.sum()), "va_rows": len(va), "tr_rows": len(tr),
             "den": int(den), "cand_recall": float(df.label.sum() / den),
             "linear_blend": R.recall_from_frame(df, "z_blend", gt), "sec": round(time.monotonic() - t0)}
    print(json.dumps({"stage": "frame_done", **stats}), flush=True)
    np.save(d / "user.npy", df["user"].to_numpy(np.int32))
    np.save(d / "item.npy", df["item"].to_numpy(np.int32))
    np.save(d / "label.npy", df["label"].to_numpy(np.float32))
    X = np.empty((len(df), len(FEATS)), np.float32)
    for k, c in enumerate(FEATS):
        X[:, k] = df[c].to_numpy(np.float32)
    del df
    gc.collect()
    np.save(d / "X.npy", X)
    (d / "frame_stats.json").write_text(json.dumps(stats, indent=2))


# ----------------------------------------------------------------------------- frames / fitting helpers

def fpath(key: str) -> Path:
    """'g<j>' = inner frame G_j; 's0'..'s3', 'test' = existing float32 caches of runs/attn2_v1/frames."""
    from src import attn2_rerank as A2

    return jdir(int(key[1:])) if key.startswith("g") else A2.fdir(key)


def arr(key: str, name: str) -> np.ndarray:
    return np.load(fpath(key) / f"{name}.npy")


def Xof(key: str) -> np.ndarray:
    return np.load(fpath(key) / "X.npy", mmap_mode="r")


def keys_of(u: np.ndarray, i: np.ndarray) -> np.ndarray:
    return u.astype(np.int64) * N_ITEMS + i.astype(np.int64)


def fit_predict(name: str, train: list[tuple[str, np.ndarray | None]], test: list[tuple[str, np.ndarray | None]],
                bag: int = 3, cols: list[int] | None = None, transform=None) -> list[np.ndarray]:
    """XGBoost (submission-26 params, 500 rounds) bag on the stacked training rows; mean probability on each test part.

    train/test: (frame key, boolean row mask or None for all rows). `cols` selects feature columns; `transform`
    (X -> X) is applied to every test part (after column selection is NOT done; it gets full-width X).
    Predictions are cached per (name, test part index, seed) under runs/sim_v1/preds.
    """
    pdir = SIM / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    paths = [[pdir / f"{name}_t{t}_seed{s}.npy" for s in range(bag)] for t in range(len(test))]
    if not all(p.exists() for ps in paths for p in ps):
        import xgboost as xgb

        cols_ = list(range(len(FEATS))) if cols is None else cols
        n = [int(m.sum()) if m is not None else len(arr(k, "user")) for k, m in train]
        X = np.empty((sum(n), len(cols_)), np.float32)
        y = np.empty(sum(n), np.float32)
        pos = 0
        for (k, m), c in zip(train, n):
            Xk = Xof(k)
            X[pos : pos + c] = (Xk[m] if m is not None else Xk)[:, cols_]
            yk = arr(k, "label")
            y[pos : pos + c] = yk[m] if m is not None else yk
            pos += c
            gc.collect()
        t0 = time.monotonic()
        dtr = xgb.QuantileDMatrix(X, y, max_bin=255)
        del X
        gc.collect()
        print(json.dumps({"fit": name, "train_rows": int(sum(n)), "train_pos": int(y.sum())}), flush=True)
        (pdir / f"{name}.json").write_text(json.dumps({"train": [k for k, _ in train], "train_rows": int(sum(n)),
                                                        "train_pos": int(y.sum()), "cols": cols_}))
        for s in range(bag):
            if all(paths[t][s].exists() for t in range(len(test))):
                continue
            model = xgb.train({**XGB_PARAMS, "seed": s}, dtr, 500)
            for t, (k, m) in enumerate(test):
                Xt = np.asarray(Xof(k)[m] if m is not None else Xof(k))
                if transform is not None:
                    Xt = transform(Xt)
                np.save(paths[t][s], model.inplace_predict(np.ascontiguousarray(Xt[:, cols_])))
                del Xt
            print(json.dumps({"fit": name, "seed": s, "sec": round(time.monotonic() - t0)}), flush=True)
            del model
            gc.collect()
        del dtr
        gc.collect()
    return [np.mean([np.load(p) for p in ps], 0) for ps in paths]


def train_info(name: str) -> dict:
    return json.loads((SIM / "preds" / f"{name}.json").read_text())


# ----------------------------------------------------------------------------- evaluation

def outer_eval() -> dict:
    """va0 evaluation objects: expected item mass (0.25 * tr0 counts), per-user denominators, va0 / tr0 keys."""
    tr0, va0 = B.split0()
    gt = Histories.from_df(va0).items
    return {"expected": 0.25 * np.bincount(tr0.item_id, minlength=N_ITEMS),
            "den": np.array([min(len(g), 20) for g in gt]),
            "va_keys": np.unique(keys_of(va0.user_id.to_numpy(), va0.item_id.to_numpy())),
            "tr_keys": np.unique(keys_of(tr0.user_id.to_numpy(), tr0.item_id.to_numpy()))}


def hits_world(u: np.ndarray, i: np.ndarray, label: np.ndarray, raw: np.ndarray, expected: np.ndarray,
               gamma: float = 0.15) -> np.ndarray:
    df = pd.DataFrame({"user": u, "item": i, "label": label})
    return B.hits_of(df, raw, expected, gamma)


def record(name: str, res: dict) -> None:
    path = SIM / "result.json"
    data = json.loads(path.read_text()) if path.exists() else {"configs": {}}
    data["configs"][name] = res
    path.write_text(json.dumps(data, indent=2))
    print(json.dumps({"result": name, **res}), flush=True)


def save_eval(name: str, hits: np.ndarray, meta: dict, vs: tuple[str, ...] = ("R_A",)) -> dict:
    """Score per-user va0 hits against the in-world references and the given cached configs."""
    ev = outer_eval()
    den = ev["den"]
    np.save(SIM / f"{name}_hits.npy", hits)
    pick = lambda c: {k: c[k] for k in ("delta", "extra_hits", "ci95", "fold0_delta", "fold1_delta")}
    res = {**meta, "recall": float(hits.sum() / den.sum()), "hits": int(hits.sum()),
           "vs_single_xgb_ref": pick(B.compare(hits, np.load(B.OUT / "xgb_hits.npy"), den)),
           "vs_aug3_xgb_ref": pick(B.compare(hits, np.load(B.OUT / "aug_1_2_xgb_hits.npy"), den))}
    for v in vs:
        if v != name and (SIM / f"{v}_hits.npy").exists():
            res[f"vs_{v}"] = pick(B.compare(hits, np.load(SIM / f"{v}_hits.npy"), den))
    record(name, res)
    return res


def paired(name: str, ref: str) -> dict:
    """Paired-user comparison of two cached sim configs on va0; stored under the config's entry."""
    den = outer_eval()["den"]
    c = B.compare(np.load(SIM / f"{name}_hits.npy"), np.load(SIM / f"{ref}_hits.npy"), den)
    c = {k: c[k] for k in ("delta", "extra_hits", "ci95", "fold0_delta", "fold1_delta")}
    path = SIM / "result.json"
    data = json.loads(path.read_text())
    data["configs"][name][f"vs_{ref}"] = c
    path.write_text(json.dumps(data, indent=2))
    print(json.dumps({"paired": name, "ref": ref, **c}), flush=True)
    return c


def s0_frame() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return arr("s0", "user"), arr("s0", "item"), arr("s0", "label")


def J_list(J: int) -> list[str]:
    return [f"g{j}" for j in range(1, J + 1)]


# ---- in-world references (G world)

def cv_inner(J: int = 1) -> None:
    """Within-G-world reranker CV: 2 folds by user % 2, train on G_1..G_J rows of train-fold users, test on G_1."""
    tr, va = inner_split(1)
    expected = 0.25 * np.bincount(tr.item_id, minlength=N_ITEMS)
    den = np.array([min(len(g), 20) for g in Histories.from_df(va).items])
    u, i, y = arr("g1", "user"), arr("g1", "item"), arr("g1", "label")
    raw = np.zeros(len(u))
    for f in (0, 1):
        tr_parts = [(k, arr(k, "user") % 2 != f) for k in J_list(J)]
        raw[u % 2 == f] = fit_predict(f"cvin_J{J}_f{f}", tr_parts, [("g1", u % 2 == f)])[0]
    hits = hits_world(u, i, y, raw, expected)
    blend = hits_world(u, i, y, Xof("g1")[:, FEATS.index("z_blend")].astype(np.float64), expected, 0.0)
    record(f"inworld_G_cv_J{J}", {"world": "G (64%)", "eval": "va01 labels, G_1 rows of test-fold users",
                                  "recall": float(hits.sum() / den.sum()), "hits": int(hits.sum()),
                                  "linear_blend_recall": float(blend.sum() / den.sum()),
                                  "train_pos_fold0": train_info(f"cvin_J{J}_f0")["train_pos"]})


# ---- A: train on G_1..G_J, apply to the split-0 frame

def run_A(J: int, name: str = "R_A", cols: list[int] | None = None, transform=None, note: str = "") -> np.ndarray:
    u, i, y = s0_frame()
    raw = fit_predict(name, [(k, None) for k in J_list(J)], [("s0", None)], cols=cols, transform=transform)[0]
    np.save(SIM / f"{name}_raw.npy", raw)
    hits = hits_world(u, i, y, raw, outer_eval()["expected"])
    info = train_info(name)
    save_eval(name, hits, {"method": note or "A: train on all G rows, predict split-0 frame", "J": J,
                           "train_rows": info["train_rows"], "train_pos": info["train_pos"]})
    return raw


# ---- B: view averaging with user cross-fitting

def B_views(J: int, name: str = "xfit") -> list[dict]:
    """Cross-fit by user % 2 over G_1..G_J; returns per-view dicts of user, item, prob (all rows)."""
    out = [{"u": arr(k, "user"), "i": arr(k, "item"), "p": np.zeros(len(arr(k, "user")))} for k in J_list(J)]
    for f in (0, 1):
        tr_parts = [(k, arr(k, "user") % 2 != f) for k in J_list(J)]
        te_parts = [(k, arr(k, "user") % 2 == f) for k in J_list(J)]
        preds = fit_predict(f"{name}_J{J}_f{f}", tr_parts, te_parts)
        for v, p in zip(out, preds):
            v["p"][v["u"] % 2 == f] = p
    return out


def average_views(views: list[dict], drop_keys: np.ndarray, mode: str) -> pd.DataFrame:
    """Drop known-history rows, then average per-view within-user percentile ranks (absent = 0) or probabilities
    (absent = 0) across views. 'rank' scores are mapped onto the sorted 'prob' scores so calibration sees a
    probability scale."""
    parts = []
    for v, d in enumerate(views):
        keep = ~np.isin(keys_of(d["u"], d["i"]), drop_keys)
        t = pd.DataFrame({"user": d["u"][keep], "item": d["i"][keep], "p": d["p"][keep]})
        t["r"] = t.groupby("user")["p"].rank(pct=True)
        t["v"] = v
        parts.append(t)
    t = pd.concat(parts, ignore_index=True)
    g = t.groupby(["user", "item"], sort=True).agg(p=("p", "sum"), r=("r", "sum"), n=("v", "size")).reset_index()
    g["p"] /= len(views)
    g["r"] /= len(views)
    if mode == "rank":
        sp = np.sort(g["p"].to_numpy())
        g["score"] = sp[np.argsort(np.argsort(g["r"].to_numpy(), kind="stable"), kind="stable")]
    else:
        g["score"] = g["p"]
    return g


def run_B(J: int) -> dict[str, pd.DataFrame]:
    ev = outer_eval()
    views = B_views(J)
    # in-world 2-split-style reference on G_1 rows (cross-fit preds of view 1) for the deployed/in-world ratio
    tr, va = inner_split(1)
    den1 = np.array([min(len(g), 20) for g in Histories.from_df(va).items])
    h1 = hits_world(views[0]["u"], views[0]["i"], arr("g1", "label"), views[0]["p"],
                    0.25 * np.bincount(tr.item_id, minlength=N_ITEMS))
    record(f"inworld_G_xfit_J{J}", {"world": "G (64%)", "eval": "va01 labels, G_1 rows, cross-fit on G_1..G_J",
                                    "recall": float(h1.sum() / den1.sum()), "hits": int(h1.sum()),
                                    "train_pos_fold0": train_info(f"xfit_J{J}_f0")["train_pos"]})
    out = {}
    for mode in ("rank", "prob"):
        g = average_views(views, ev["tr_keys"], mode)
        g["label"] = np.isin(keys_of(g["user"].to_numpy(), g["item"].to_numpy()), ev["va_keys"]).astype(np.int32)
        hits = hits_world(g["user"].to_numpy(), g["item"].to_numpy(), g["label"].to_numpy(), g["score"].to_numpy(),
                          ev["expected"])
        save_eval(f"R_B_{mode}_J{J}", hits, {"method": f"B: cross-fit view average ({mode})", "J": J,
                                             "rows": len(g), "cand_positives": int(g["label"].sum()),
                                             "cand_recall": float(g["label"].sum() / ev["den"].sum())})
        g.to_pickle(SIM / f"B_{mode}_J{J}.pkl")
        out[mode] = g
    return out


def rank_blend_rows(a: pd.DataFrame, b: pd.DataFrame, w: float) -> pd.DataFrame:
    """Within-user percentile-rank blend (1-w)*a + w*b over the union of rows (absent = 0); score mapped onto a's
    sorted scores (a's absent rows count as its minimum)."""
    m = a[["user", "item", "score"]].merge(b[["user", "item", "score"]], on=["user", "item"], how="outer",
                                           suffixes=("_a", "_b"))
    ra = m.groupby("user")["score_a"].rank(pct=True).fillna(0).to_numpy()
    rb = m.groupby("user")["score_b"].rank(pct=True).fillna(0).to_numpy()
    r = (1 - w) * ra + w * rb
    sa = np.sort(m["score_a"].fillna(m["score_a"].min()).to_numpy())
    m["score"] = sa[np.argsort(np.argsort(r, kind="stable"), kind="stable")]
    return m[["user", "item", "score"]]


def run_AB(J: int, a_name: str = "R_A", b_mode: str = "rank", weights=(0.25, 0.5, 0.75)) -> None:
    ev = outer_eval()
    u, i, _ = s0_frame()
    a = pd.DataFrame({"user": u, "item": i, "score": np.load(SIM / f"{a_name}_raw.npy")})
    b = pd.read_pickle(SIM / f"B_{b_mode}_J{J}.pkl")
    for w in weights:
        m = rank_blend_rows(a, b, w)
        lab = np.isin(keys_of(m["user"].to_numpy(), m["item"].to_numpy()), ev["va_keys"]).astype(np.int32)
        hits = hits_world(m["user"].to_numpy(), m["item"].to_numpy(), lab, m["score"].to_numpy(), ev["expected"])
        save_eval(f"AB_{a_name}_{b_mode}_J{J}_w{w}", hits, {"method": f"rank blend {a_name} / B({b_mode}) weight on B {w}",
                                                            "J": J})


# ---- C: make A's inputs look like its training world

def quantile_map(src_key: str, dst_keys: list[str], n_q: int = 2001):
    """Per-feature global CDF matching of the src frame's columns onto the pooled distribution of dst frames."""
    qs = np.linspace(0, 1, n_q)
    rng = np.random.default_rng(0)
    src, dst = [], []
    s0 = Xof(src_key)
    idx0 = np.sort(rng.choice(len(s0), 2_000_000, replace=False))
    S = np.asarray(s0[idx0])
    G = np.concatenate([np.asarray(Xof(k)[np.sort(rng.choice(len(Xof(k)), 2_000_000 // len(dst_keys), replace=False))])
                        for k in dst_keys])
    for c in range(len(FEATS)):
        a, b = S[:, c], G[:, c]
        src.append(np.nanquantile(a, qs))
        dst.append(np.nanquantile(b, qs))

    def tf(X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float32, copy=True)
        for c in range(len(FEATS)):
            xs, ys = src[c], dst[c]
            # ties in the source quantiles (discrete features): average target over each tied block
            ux, inv = np.unique(xs, return_inverse=True)
            uy = np.bincount(inv, weights=ys) / np.bincount(inv)
            col = X[:, c]
            ok = ~np.isnan(col)
            if len(ux) == 1:
                continue
            col[ok] = np.interp(col[ok], ux, uy)
            X[:, c] = col
        return X
    return tf


COUNT_COLS: Final = {"item_logpop": "log1p", "user_len": "lin", "ease_npos": "lin", "cg_npos": "lin"}


def count_rescale(factor: float = 0.8, cols: dict = COUNT_COLS):
    def tf(X: np.ndarray) -> np.ndarray:
        X = np.array(X, dtype=np.float32, copy=True)
        for name, kind in cols.items():
            c = FEATS.index(name)
            X[:, c] = np.log1p(factor * np.expm1(X[:, c])) if kind == "log1p" else X[:, c] * factor
        return X
    return tf


def domain_shift(J: int = 1, max_rank: int = 50, n: int = 1_000_000) -> dict:
    """Domain classifier G_1 rows vs split-0 rows (blend_rank <= max_rank): 2-fold-by-user AUC, gain importance,
    and per-feature univariate AUC."""
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    br = FEATS.index("blend_rank")
    parts, users, ys = [], [], []
    for key, lab in (("g1", 1), ("s0", 0)):
        X = Xof(key)
        sel = np.flatnonzero(np.asarray(X[:, br]) <= max_rank)
        sel = np.sort(rng.choice(sel, min(n, len(sel)), replace=False))
        parts.append(np.asarray(X[sel]))
        users.append(arr(key, "user")[sel])
        ys.append(np.full(len(sel), lab, np.float32))
    X, u, y = np.concatenate(parts), np.concatenate(users), np.concatenate(ys)
    del parts
    p = np.zeros(len(y))
    gain = {}
    for f in (0, 1):
        tr, te = u % 2 != f, u % 2 == f
        m = xgb.train({**XGB_PARAMS, "seed": 0, "max_depth": 6, "eta": 0.1}, xgb.DMatrix(X[tr], y[tr], feature_names=FEATS), 200)
        p[te] = m.predict(xgb.DMatrix(X[te], feature_names=FEATS))
        for k, v in m.get_score(importance_type="total_gain").items():
            gain[k] = gain.get(k, 0) + v
    tot = sum(gain.values())
    uni = {}
    for c, name in enumerate(FEATS):
        col = np.nan_to_num(X[:, c], nan=-1e9)
        a = roc_auc_score(y, col)
        uni[name] = round(float(max(a, 1 - a)), 4)
    res = {"J": J, "max_rank": max_rank, "rows_each": int(len(y) // 2), "auc": float(roc_auc_score(y, p)),
           "gain_share": dict(sorted(((k, round(v / tot, 4)) for k, v in gain.items()), key=lambda kv: -kv[1])),
           "univariate_auc": dict(sorted(uni.items(), key=lambda kv: -kv[1]))}
    record("domain_classifier", res)
    return res


# ----------------------------------------------------------------------------- real-world submissions

REAL_VIEWS: Final = ["s0", "s1", "s2", "s3"]


def write_rows(t: pd.DataFrame, out: str) -> None:
    """Submission-26 post-processing on an arbitrary (user, item, score) row set: calibration 0.15 with
    0.25 * full-train counts, edge boost 1.5, top 20 per user (adapted from attn2_rerank.write_submission)."""
    from src.data import load_test_users

    assert not Path(out).exists(), f"refusing to overwrite {out}"
    full = load_train()
    tr, va = B.split0()
    ti = t["item"].to_numpy().astype(np.int64)
    rr = R.calibrate(t["score"].to_numpy(np.float64), ti, 0.25 * np.bincount(full.item_id, minlength=N_ITEMS), 0.15)
    rr = rr * (R.edge_ratio(full, tr, va) ** 1.5)[ti]
    d = pd.DataFrame({"user": t["user"].to_numpy(), "item": ti, "rr": rr})
    top = d.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    assert (top.groupby("user").size() == 20).all()
    rec = top.groupby("user")["item"].apply(lambda s: " ".join(map(str, s)))
    users = load_test_users()
    assert rec.reindex(users).notna().all()
    pd.DataFrame({"user_id": users, "item_id": rec.reindex(users).to_numpy()}).to_csv(out, index=False)
    print(json.dumps({"wrote": out, "rows": len(d)}), flush=True)


def real_B(mode: str = "rank") -> pd.DataFrame:
    """Real-world twin of B: cross-fit by user % 2 on frames s0..s3, drop every full-train history item,
    average the four views."""
    path = SIM / f"real_B_{mode}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    views = [{"u": arr(k, "user"), "i": arr(k, "item"), "p": np.zeros(len(arr(k, "user")))} for k in REAL_VIEWS]
    for f in (0, 1):
        tr_parts = [(k, arr(k, "user") % 2 != f) for k in REAL_VIEWS]
        te_parts = [(k, arr(k, "user") % 2 == f) for k in REAL_VIEWS]
        preds = fit_predict(f"real_xfit_f{f}", tr_parts, te_parts)
        for v, p in zip(views, preds):
            v["p"][v["u"] % 2 == f] = p
    full = load_train()
    g = average_views(views, np.unique(keys_of(full.user_id.to_numpy(), full.item_id.to_numpy())), mode)
    g = g[["user", "item", "score", "n"]]
    g.to_pickle(path)
    print(json.dumps({"real_B_rows": len(g), "users": int(g["user"].nunique()),
                      "min_rows_per_user": int(g.groupby("user").size().min())}), flush=True)
    return g


def real_test_raw(name: str, frames: list[str], cols: list[int] | None = None, transform=None) -> np.ndarray:
    """Real-world twin of A-type fixes: train on all rows of `frames`, predict the test frame."""
    return fit_predict(f"real_{name}", [(k, None) for k in frames], [("test", None)], cols=cols, transform=transform)[0]


def submit(method: str, out: str, hedge: str | None = None) -> None:
    """method: 'B_rank' | 'B_prob' | 'AB_rank_w<w>'; hedge: also write a 50/50 rank blend with submission 26."""
    from src import attn2_rerank as A2

    test = pd.DataFrame({"user": arr("test", "user"), "item": arr("test", "item"), "score": A2.test_raw_sub26()})
    if method.startswith("C2"):  # A-type fix: train on frames s0..s(K-1), transform the test frame
        K = int(method.split("_k")[1]) if "_k" in method else 3
        cols = {"C2": COUNT_COLS, "C2all": {**COUNT_COLS, "ease_neg": "lin", "cg_neg": "lin"},
                "C2pop": {"item_logpop": "log1p"}}[method.split("_k")[0]]
        raw = real_test_raw(method, [f"s{k}" for k in range(K)], transform=count_rescale(0.8, cols))
        np.save(SIM / f"test_raw_{method}.npy", raw)
        t = pd.DataFrame({"user": test["user"], "item": test["item"], "score": raw})
    elif method.startswith("B_"):
        t = real_B(method[2:])[["user", "item", "score"]]
    elif method.startswith("AB_"):
        _, bm, w = method.split("_")
        t = rank_blend_rows(test, real_B(bm)[["user", "item", "score"]], float(w[1:]))
    else:
        raise ValueError(method)
    write_rows(t, out)
    if hedge:
        write_rows(rank_blend_rows(test, t, 0.5), hedge)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["attn", "frame", "build", "cvin", "A", "B", "AB", "shift", "C1", "C2", "C3", "submit"])
    p.add_argument("--method")
    p.add_argument("--out")
    p.add_argument("--hedge", default=None)
    p.add_argument("--j", type=int, nargs="+", default=[1, 2])
    p.add_argument("--J", type=int, default=2)
    p.add_argument("--drop", nargs="*", default=[])
    p.add_argument("--name", default=None)
    a = p.parse_args()
    if a.cmd in ("attn", "frame", "build"):
        for j in a.j:
            jdir(j).mkdir(parents=True, exist_ok=True)
    if a.cmd in ("attn", "build"):
        for j in a.j:
            train_attn(j)
    if a.cmd in ("frame", "build"):
        for j in a.j:
            build_frame(j)
    if a.cmd == "cvin":
        cv_inner(a.J)
    elif a.cmd == "A":
        run_A(a.J)
    elif a.cmd == "B":
        run_B(a.J)
    elif a.cmd == "AB":
        run_AB(a.J)
    elif a.cmd == "shift":
        domain_shift()
    elif a.cmd == "C1":
        run_A(a.J, f"C1_qmap_J{a.J}", transform=quantile_map("s0", J_list(a.J)), note="A + global quantile mapping of s0 onto G")
    elif a.cmd == "C2":
        run_A(a.J, f"C2_count0.8_J{a.J}", transform=count_rescale(), note="A + count features x0.8")
    elif a.cmd == "C3":
        cols = [c for c, f in enumerate(FEATS) if f not in a.drop]
        run_A(a.J, a.name or f"C3_drop_J{a.J}", cols=cols, note=f"A without {a.drop}")
    elif a.cmd == "submit":
        submit(a.method, a.out, a.hedge)


if __name__ == "__main__":
    main()

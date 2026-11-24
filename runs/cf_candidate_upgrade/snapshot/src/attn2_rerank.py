"""Reranker experiments / submissions with attn2 features on top of submission 26's frames.

Frames ("s0" = split-0 evaluation frame, "s1".."s4" = extra holdout splits, "test") are cached once as
float32 .npy (base features, label, user, item) under runs/attn2_v1/frames/<frame>/; extra feature columns
are stored next to them as <col>.npy aligned with the frame's row order.

Evaluation is identical to src/boost_split.run_cv / src/boost_cv: 2 folds by user id % 2, train on split-0 +
split-k rows of train-fold users, evaluate on split-0 rows of test-fold users, calibration 0.15, micro
Recall@20, paired-user CI.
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

from src import boost_cv as B
from src.data import N_ITEMS, N_USERS, load_test_users, load_train, split

OUT: Final = Path("runs/attn2_v1")
FR: Final = OUT / "frames"
PRED: Final = OUT / "preds"
AUG_REF: Final = 0.07118924575906801  # submission 26 config (aug_1_2_xgb)
SINGLE_REF: Final = B.BASELINE_CV  # submission 24 config (single split, LightGBM bag 5)
SOURCES: Final = {"s0": B.FRAME, "test": B.OUT / "test_frame.pkl",
                  **{f"s{k}": B.OUT / f"split{k}" / "frame.pkl" for k in range(1, 6)}}


def fdir(frame: str) -> Path:
    return FR / frame


def cache_frame(frame: str) -> None:
    d = fdir(frame)
    if (d / "X.npy").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    df = pd.read_pickle(SOURCES[frame])
    np.save(d / "user.npy", df["user"].to_numpy(np.int32))
    np.save(d / "item.npy", df["item"].to_numpy(np.int32))
    if "label" in df:
        np.save(d / "label.npy", df["label"].to_numpy(np.float32))
    X = np.empty((len(df), len(B.BASE_FEATURES)), np.float32)
    for j, c in enumerate(B.BASE_FEATURES):
        X[:, j] = df[c].to_numpy(np.float32)
    del df
    gc.collect()
    np.save(d / "X.npy", X)
    print(json.dumps({"cached": frame, "rows": len(X)}), flush=True)


def load_X(frame: str, extra: list[str], mmap: bool = True) -> np.ndarray:
    X = np.load(fdir(frame) / "X.npy", mmap_mode="r" if mmap else None)
    if not extra:
        return X
    cols = [np.load(fdir(frame) / f"{c}.npy")[:, None] for c in extra]
    return np.concatenate([np.asarray(X), *cols], 1)


def train_df_of(frame: str) -> pd.DataFrame:
    if frame == "test":
        return load_train()
    return split(load_train(), "random", 0.2, int(frame[1:]))[0]


# ----------------------------------------------------------------------------- features

def make_feats(frame: str, name: str, ckpts: list[str]) -> None:
    from src.attn2 import frame_feats
    from src.train import pick_device

    cache_frame(frame)
    d = fdir(frame)
    if (d / f"z_{name}.npy").exists():
        return
    u, i = np.load(d / "user.npy"), np.load(d / "item.npy")
    t0 = time.monotonic()
    out = frame_feats(u, i, train_df_of(frame), ckpts, name, pick_device())
    for k, v in out.items():
        np.save(d / f"{k}.npy", v.astype(np.float32))
        print(json.dumps({"feat": k, "frame": frame, "nan": float(np.isnan(v).mean()), "mean": float(np.nanmean(v))}),
              flush=True)
    print(json.dumps({"feats_done": name, "frame": frame, "sec": round(time.monotonic() - t0)}), flush=True)


# ----------------------------------------------------------------------------- evaluation

def record(name: str, result: dict) -> None:
    path = OUT / "result.json"
    data = json.loads(path.read_text()) if path.exists() else {"aug_ref_cv": AUG_REF, "single_ref_cv": SINGLE_REF,
                                                                "configs": {}}
    data["configs"][name] = result
    path.write_text(json.dumps(data, indent=2))
    print(json.dumps({"result": name, **result}), flush=True)


def evaluate(name: str, raw: np.ndarray, meta: dict) -> np.ndarray:
    d = fdir("s0")
    df = pd.DataFrame({"user": np.load(d / "user.npy"), "item": np.load(d / "item.npy"), "label": np.load(d / "label.npy")})
    expected, den = B.gt_denominators()
    hits = B.hits_of(df, raw, expected)
    np.save(OUT / f"{name}_hits.npy", hits)
    np.save(OUT / f"{name}_raw.npy", raw)
    single = np.load(B.BASE_PRED / "baseline_hits.npy")
    aug = np.load(B.OUT / "aug_1_2_xgb_hits.npy")
    res = {**meta, "cv": float(hits.sum() / den.sum()), "hits": int(hits.sum()),
           "vs_aug_ref": B.compare(hits, aug, den), "vs_single_ref": B.compare(hits, single, den)}
    if meta.get("paired_ref"):
        res["vs_" + meta["paired_ref"]] = B.compare(hits, np.load(OUT / f"{meta['paired_ref']}_hits.npy"), den)
    for v in [k for k in res if k.startswith("vs_")]:
        res[v] = {k: res[v][k] for k in ("delta", "extra_hits", "ci95", "fold0_delta", "fold1_delta")}
    record(name, res)
    return hits


def cv_single(name: str, extra: list[str], bag: int = 5) -> None:
    """Submission-24 setup (split-0 frame only, LightGBM bag 5) with extra columns."""
    cache_frame("s0")
    d = fdir("s0")
    feats = B.BASE_FEATURES + extra
    df = pd.DataFrame(load_X("s0", extra, mmap=False), columns=feats)
    df["user"], df["label"] = np.load(d / "user.npy"), np.load(d / "label.npy")
    B.PRED_DIR = PRED  # cache predictions under runs/attn2_v1/preds
    raw = B.fit_oof(df, name, feats, df["user"].to_numpy() % 2, range(bag))
    del df
    evaluate(name, raw, {"setup": "single_split_lgb", "features": extra, "bag": bag, "paired_ref": None})


def cv_aug(name: str, ks: list[int], extra: list[str], bag: int = 3, paired_ref: str | None = None) -> None:
    """Submission-26 setup (split 0 + splits ks, XGBoost bag 3) with extra columns."""
    for f in ["s0", *[f"s{k}" for k in ks]]:
        cache_frame(f)
    u0 = np.load(fdir("s0") / "user.npy")
    f0 = u0 % 2
    raw = np.zeros(len(u0))
    PRED.mkdir(parents=True, exist_ok=True)
    for fold in (0, 1):
        paths = [PRED / f"{name}_fold{fold}_seed{s}.npy" for s in range(bag)]
        if not all(p.exists() for p in paths):
            import xgboost as xgb

            t0 = time.monotonic()
            Xs, ys = [], []
            for f in ["s0", *[f"s{k}" for k in ks]]:
                m = np.load(fdir(f) / "user.npy") % 2 != fold
                Xs.append(load_X(f, extra)[m])
                ys.append(np.load(fdir(f) / "label.npy")[m])
            X, y = np.concatenate(Xs), np.concatenate(ys)
            del Xs, ys
            # QuantileDMatrix: predictions verified bit-identical to boost_cv.fit_xgb's DMatrix path
            # (runs/attn2_v1/repro_qdm.log) at a fraction of the memory; built once per fold.
            dtr = xgb.QuantileDMatrix(X, y, max_bin=255)
            del X
            Xte = np.ascontiguousarray(load_X("s0", extra)[f0 == fold])
            gc.collect()
            for s, path in enumerate(paths):
                if path.exists():
                    continue
                p = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 5, "eta": 0.05,
                     "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5.0, "lambda": 10.0,
                     "max_bin": 255, "nthread": 8, "seed": s}
                np.save(path, xgb.train(p, dtr, 500).inplace_predict(Xte))
                print(json.dumps({"fit": name, "fold": fold, "seed": s, "sec": round(time.monotonic() - t0)}), flush=True)
            del dtr, Xte, y
            gc.collect()
        raw[f0 == fold] = np.mean([np.load(p) for p in paths], 0)
    evaluate(name, raw, {"setup": "aug_xgb", "augment_splits": ks, "features": extra, "bag": bag,
                         "paired_ref": paired_ref})


def blend(name: str, members: list[str], weights: list[float], paired_ref: str | None = None) -> None:
    """Within-user rank blend of cached raw predictions (names of runs/attn2_v1 or runs/boost_v1 *_raw.npy)."""
    u = np.load(fdir("s0") / "user.npy")
    raws = [np.load(OUT / f"{m}_raw.npy") if (OUT / f"{m}_raw.npy").exists() else np.load(B.OUT / f"{m}_raw.npy")
            for m in members]
    ranks = [pd.Series(r).groupby(u).rank(pct=True).to_numpy() for r in raws]
    raw = sum(w * r for w, r in zip(weights, ranks)) / sum(weights)
    raw = np.sort(raws[0])[np.argsort(np.argsort(raw, kind="stable"), kind="stable")]
    evaluate(name, raw, {"setup": "rank_blend", "members": members, "weights": weights, "paired_ref": paired_ref})


# ----------------------------------------------------------------------------- test submission

def submit(out: str, ks: list[int], extra: list[str], bag: int = 3, tag: str = "") -> None:
    import xgboost as xgb

    from src import rerank as R

    frames = ["s0", *[f"s{k}" for k in ks]]
    for f in frames + ["test"]:
        cache_frame(f)

    def build_dtrain():
        # one preallocated array -> QuantileDMatrix (an iterator-built QDM trained ~4x slower here: uint32 bins)
        n = [len(np.load(fdir(f) / "user.npy", mmap_mode="r")) for f in frames]
        X = np.empty((sum(n), len(B.BASE_FEATURES) + len(extra)), np.float32)
        y = np.empty(sum(n), np.float32)
        pos = 0
        for f, k in zip(frames, n):
            X[pos : pos + k] = load_X(f, extra)
            y[pos : pos + k] = np.load(fdir(f) / "label.npy")
            pos += k
            gc.collect()
        d = xgb.QuantileDMatrix(X, y, max_bin=255)
        del X
        gc.collect()
        return d

    models = []
    dtrain = None
    for s in range(bag):
        path = OUT / f"test_model_{tag}_seed{s}.json"
        if not path.exists():
            if dtrain is None:
                dtrain = build_dtrain()
            p = {"objective": "binary:logistic", "tree_method": "hist", "max_depth": 5, "eta": 0.05,
                 "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5.0, "lambda": 10.0,
                 "max_bin": 255, "nthread": 8, "seed": s}
            t0 = time.monotonic()
            xgb.train(p, dtrain, 500).save_model(str(path))
            print(json.dumps({"test_model": s, "rows": dtrain.num_row(), "sec": round(time.monotonic() - t0)}), flush=True)
        m = xgb.Booster()
        m.load_model(str(path))
        models.append(m)
    del dtrain
    gc.collect()
    Z = np.ascontiguousarray(load_X("test", extra))
    rr = np.mean([m.inplace_predict(Z) for m in models], 0)
    del Z
    np.save(OUT / f"test_raw_{tag}.npy", rr)
    write_submission(rr, out)


def write_submission(rr: np.ndarray, out: str) -> None:
    """Submission-26 post-processing (calibration 0.15, edge boost 1.5) of raw test-frame scores -> CSV."""
    from src import rerank as R

    full = load_train()
    tr, va = B.split0()
    ti = np.load(fdir("test") / "item.npy").astype(np.int64)
    rr = R.calibrate(rr, ti, 0.25 * np.bincount(full.item_id, minlength=N_ITEMS), 0.15)
    rr = rr * (R.edge_ratio(full, tr, va) ** 1.5)[ti]
    t = pd.DataFrame({"user": np.load(fdir("test") / "user.npy"), "item": ti, "rr": rr})
    top = t.sort_values(["user", "rr"], ascending=[True, False]).groupby("user").head(20)
    rec = top.groupby("user")["item"].apply(lambda s: " ".join(map(str, s)))
    users = load_test_users()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    assert not Path(out).exists(), f"refusing to overwrite {out}"
    pd.DataFrame({"user_id": users, "item_id": rec.reindex(users).to_numpy()}).to_csv(out, index=False)
    print(json.dumps({"wrote": out}), flush=True)


def test_raw_sub26() -> np.ndarray:
    """Raw test scores of submission 26's saved XGBoost models (runs/boost_v1/test_model_xgb_k1_2_seed*.json)."""
    import xgboost as xgb

    path = OUT / "test_raw_sub26.npy"
    if path.exists():
        return np.load(path)
    Z = np.ascontiguousarray(load_X("test", []))
    preds = []
    for s in range(3):
        m = xgb.Booster()
        m.load_model(str(B.OUT / f"test_model_xgb_k1_2_seed{s}.json"))
        preds.append(m.inplace_predict(Z))
    rr = np.mean(preds, 0)
    np.save(path, rr)
    return rr


def submit_blend(out: str, members: list[str], weights: list[float]) -> None:
    """Test-side twin of blend(): within-user rank blend of raw test scores, mapped to the first member's scale."""
    u = np.load(fdir("test") / "user.npy")
    raws = [test_raw_sub26() if m == "sub26" else np.load(OUT / f"test_raw_{m}.npy") for m in members]
    ranks = [pd.Series(r).groupby(u).rank(pct=True).to_numpy() for r in raws]
    raw = sum(w * r for w, r in zip(weights, ranks)) / sum(weights)
    raw = np.sort(raws[0])[np.argsort(np.argsort(raw, kind="stable"), kind="stable")]
    write_submission(raw, out)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["cache", "feats", "cv1", "cvaug", "blend", "submit", "submit_blend", "sub26raw"])
    p.add_argument("--frame", nargs="*", default=[])
    p.add_argument("--name")
    p.add_argument("--ckpts", nargs="*", default=[])
    p.add_argument("--extra", nargs="*", default=[])
    p.add_argument("--k", type=int, nargs="*", default=[1, 2])
    p.add_argument("--bag", type=int, default=None)
    p.add_argument("--members", nargs="*", default=[])
    p.add_argument("--weights", nargs="*", type=float, default=[])
    p.add_argument("--paired-ref", dest="paired_ref", default=None)
    p.add_argument("--out")
    p.add_argument("--tag", default="")
    a = p.parse_args()
    if a.cmd == "cache":
        for f in a.frame:
            cache_frame(f)
    elif a.cmd == "feats":
        for f in a.frame:
            ck = [c.replace("{F}", f) for c in a.ckpts]
            make_feats(f, a.name, ck)
    elif a.cmd == "cv1":
        cv_single(a.name, a.extra, a.bag or 5)
    elif a.cmd == "cvaug":
        cv_aug(a.name, a.k, a.extra, a.bag or 3, a.paired_ref)
    elif a.cmd == "blend":
        blend(a.name, a.members, a.weights or [1.0] * len(a.members), a.paired_ref)
    elif a.cmd == "submit_blend":
        submit_blend(a.out, a.members, a.weights or [1.0] * len(a.members))
    elif a.cmd == "sub26raw":
        test_raw_sub26()
    else:
        submit(a.out, a.k, a.extra, a.bag or 3, a.tag)


if __name__ == "__main__":
    main()
